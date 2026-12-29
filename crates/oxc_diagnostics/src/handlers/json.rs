use std::fmt::{self, Write};

use crate::{Severity, protocol::Diagnostic, source_impls::SpanScanner};

/// Renders diagnostics as machine-readable JSON.
#[derive(Debug, Clone, Default)]
pub struct JSONReportHandler;

impl JSONReportHandler {
    /// Create a new [`JSONReportHandler`]. There are no customization
    /// options.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

struct Escape<'a>(&'a str);

impl fmt::Display for Escape<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for character in self.0.chars() {
            match character {
                '\\' => f.write_str(r"\\")?,
                '"' => f.write_str(r#"\""#)?,
                '\r' => f.write_str(r"\r")?,
                '\n' => f.write_str(r"\n")?,
                '\t' => f.write_str(r"\t")?,
                '\u{08}' => f.write_str(r"\b")?,
                '\u{0c}' => f.write_str(r"\f")?,
                '\u{00}'..='\u{1f}' => write!(f, r"\u{:04x}", character as u32)?,
                _ => f.write_char(character)?,
            }
        }
        Ok(())
    }
}

const fn escape(input: &'_ str) -> Escape<'_> {
    Escape(input)
}

impl JSONReportHandler {
    /// Render a [`Diagnostic`].
    ///
    /// # Errors
    ///
    /// Returns an error when writing the rendered report fails.
    pub fn render_report(
        &self,
        f: &mut impl fmt::Write,
        diagnostic: &dyn Diagnostic,
    ) -> fmt::Result {
        self.render_reports(f, [diagnostic])
    }

    /// Render comma-separated JSON diagnostics in order, reusing the line index
    /// while consecutive diagnostics share the same source.
    ///
    /// # Errors
    ///
    /// Returns an error when writing the rendered reports fails.
    #[expect(clippy::unused_self, reason = "keeps a consistent renderer API")]
    pub fn render_reports<'a>(
        &self,
        f: &mut impl fmt::Write,
        diagnostics: impl IntoIterator<Item = &'a dyn Diagnostic>,
    ) -> fmt::Result {
        let mut scanner = None;
        for (index, diagnostic) in diagnostics.into_iter().enumerate() {
            if index != 0 {
                f.write_str(",\n")?;
            }
            Self::render_report_with_scanner(f, diagnostic, &mut scanner)?;
        }
        Ok(())
    }

    fn render_report_with_scanner<'a>(
        f: &mut impl fmt::Write,
        diagnostic: &'a dyn Diagnostic,
        scanner: &mut Option<SpanScanner<'a>>,
    ) -> fmt::Result {
        write!(f, r#"{{"message": "{}","#, escape(&diagnostic.to_string()))?;
        if let Some(code) = diagnostic.code() {
            write!(f, r#""code": "{}","#, escape(&code))?;
        }
        let severity = match diagnostic.severity() {
            Some(Severity::Error) | None => "error",
            Some(Severity::Warning) => "warning",
            Some(Severity::Advice) => "advice",
        };
        write!(f, r#""severity": "{severity}","#)?;
        if let Some(url) = diagnostic.url() {
            write!(f, r#""url": "{}","#, escape(&url))?;
        }
        if let Some(help) = diagnostic.help() {
            write!(f, r#""help": "{}","#, escape(&help))?;
        }
        if let Some(note) = diagnostic.note() {
            write!(f, r#""note": "{}","#, escape(&note))?;
        }
        let source = diagnostic.source_code();
        if let Some(source) = source {
            write!(f, r#""filename": "{}","#, escape(source.name().unwrap_or_default()))?;
        }
        f.write_str(r#""labels": ["#)?;
        match source {
            Some(source) if scanner.as_ref().is_some_and(|s| s.is_for(source.data())) => {}
            Some(source) => *scanner = Some(SpanScanner::new(source.data(), 0, 0)),
            None => *scanner = None,
        }
        for (index, label) in diagnostic.labels().iter().enumerate() {
            if index > 0 {
                f.write_char(',')?;
            }
            f.write_char('{')?;
            if let Some(label_name) = label.label() {
                write!(f, r#""label": "{}","#, escape(label_name))?;
            }
            f.write_str(r#""span": {"#)?;
            write!(f, r#""offset": {},"#, label.offset())?;
            write!(f, r#""length": {},"#, label.len())?;

            if let Some(location) =
                scanner.as_mut().and_then(|scanner| scanner.read_span(label.span()))
            {
                write!(f, r#""line": {},"#, location.line() + 1)?;
                write!(f, r#""column": {}"#, location.column() + 1)?;
            } else {
                f.write_str(r#""line": null,"column": null"#)?;
            }

            f.write_str("}}")?;
        }
        f.write_str("]}")
    }
}

#[test]
fn test_escape() {
    assert_eq!(escape("a\nb").to_string(), r"a\nb");
    assert_eq!(escape("C:\\Oxc").to_string(), r"C:\\Oxc");
}

#[test]
fn batch_render_matches_individual_reports() {
    use crate::{Error, NamedSource, OxcDiagnostic};
    use oxc_span::Span;

    let source = NamedSource::new("input.ts", "one\r\n二\nthree");
    let diagnostics: [Error; 6] = [
        OxcDiagnostic::warn("first").with_label(Span::new(0, 3)).with_source_code(source.clone()),
        OxcDiagnostic::warn("later").with_label(Span::new(9, 14)).with_source_code(source.clone()),
        OxcDiagnostic::warn("earlier")
            .with_labels([Span::new(0, 3), Span::new(5, 8)])
            .with_source_code(source),
        OxcDiagnostic::warn("same filename")
            .with_label(Span::new(5, 8))
            .with_source_code(NamedSource::new("input.ts", "abcdefghijklmn")),
        OxcDiagnostic::warn("no source").with_label(Span::new(0, 1)).into(),
        OxcDiagnostic::warn("empty").with_source_code(NamedSource::new("empty.ts", "")),
    ];
    let handler = JSONReportHandler::new();
    let mut expected = String::new();
    for (i, diagnostic) in diagnostics.iter().enumerate() {
        if i != 0 {
            expected.push_str(",\n");
        }
        handler.render_report(&mut expected, diagnostic.as_ref()).unwrap();
    }

    let mut actual = String::new();
    handler
        .render_reports(&mut actual, diagnostics.iter().map(|d| d.as_ref() as &dyn Diagnostic))
        .unwrap();
    assert_eq!(actual, expected);
}
