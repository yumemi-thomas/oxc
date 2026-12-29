//! Controlled output variants for the direct recognizer. Failed attempts use
//! the same typed fallback as CompactTree::parse_or_typed, without projection.

use super::{
    CompactTree, Node,
    direct::{self, Output},
};
use crate::{
    Kind, Lexer, NoTokensParserConfig, ParserReturn, Source, Token, ValidSource,
    config::NoTokensLexerConfig,
    invalid_parser_return,
    lexer::{parse_float, parse_int},
};
use oxc_ast::AstType;
use std::hint::black_box;

#[repr(C)]
struct Record<const PAD: usize> {
    node: Node,
    padding: [u8; PAD],
}

const _: () = {
    assert!(size_of::<Record<0>>() == 16);
    assert!(size_of::<Record<16>>() == 32);
    assert!(size_of::<Record<48>>() == 64);
};

/// Benchmark-only compact output builder.
///
/// PAD counts initialized extra bytes per node. EAGER forces conversion and
/// lookup, without retaining a second value array. DISCARD keeps only the
/// last node and count needed for precedence, arrow resolution and validation.
pub struct Builder<const PAD: usize, const EAGER: bool, const DISCARD: bool> {
    records: Vec<Record<PAD>>,
    previous: Option<Node>,
    count: usize,
}

impl<const P: usize, const E: bool, const D: bool> Default for Builder<P, E, D> {
    fn default() -> Self {
        Self { records: Vec::new(), previous: None, count: 0 }
    }
}

impl<const P: usize, const E: bool, const D: bool> Output for Builder<P, E, D> {
    fn len(&self) -> usize {
        if D { self.count } else { self.records.len() }
    }

    fn push(&mut self, node: Node) {
        if D {
            self.previous = Some(node);
            self.count += 1;
        } else {
            self.records.push(Record { node, padding: [0; P] });
        }
    }

    fn last(&self) -> Option<&Node> {
        if D { self.previous.as_ref() } else { self.records.last().map(|r| &r.node) }
    }

    fn last_mut(&mut self) -> Option<&mut Node> {
        if D { self.previous.as_mut() } else { self.records.last_mut().map(|r| &mut r.node) }
    }

    fn local_exports(&mut self, first: usize) {
        // This fixup only affects earlier output, never the current token or
        // last node. The discard control has no earlier records to update.
        if !D {
            for i in first..self.records.len() {
                let node = self.records[i].node;
                if node.kind == AstType::ExportSpecifier {
                    self.records[node.first as usize].node.kind = AstType::IdentifierReference;
                }
            }
        }
    }

    fn literal(&mut self, lexer: &Lexer<'_, NoTokensLexerConfig>, token: Token) {
        if E {
            let sep = token.has_separator();
            match token.kind() {
                Kind::Str => {
                    black_box(lexer.get_js_string(token));
                }
                Kind::Decimal => {
                    let _ = black_box(parse_int(lexer.get_string(token), Kind::Decimal, sep));
                }
                Kind::Float => {
                    let _ = black_box(parse_float(lexer.get_string(token), sep));
                }
                _ => unreachable!(),
            }
        }
    }
}

impl<const P: usize, const E: bool, const D: bool> Builder<P, E, D> {
    pub fn parse<'a>(&mut self, source: Source<'a>) -> Option<ParserReturn<'a>> {
        self.clear();
        let ty = source.source_type();
        let arena = source.allocator();
        let source = match ValidSource::new(source) {
            Ok(source) => source,
            Err(e) => return Some(invalid_parser_return(e, ty, arena, false)),
        };
        if direct::parse(self, &source) {
            return None;
        }
        self.clear();
        Some(Source::parse_valid_source(source, CompactTree::options(), NoTokensParserConfig))
    }

    fn clear(&mut self) {
        self.records.clear();
        self.count = 0;
        self.previous = None;
    }

    pub fn node_count(&self) -> usize {
        self.len()
    }
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.records.iter().map(|r| &r.node)
    }
    pub fn storage_bytes(&self) -> usize {
        self.records.capacity() * size_of::<Record<P>>()
    }
}

#[cfg(test)]
pub(super) fn verify(
    text: &str,
    ty: oxc_span::SourceType,
    expected: &CompactTree,
    status: &super::ParseStatus,
) {
    fn check<const P: usize, const E: bool, const D: bool>(
        text: &str,
        ty: oxc_span::SourceType,
        expected: &CompactTree,
        status: &super::ParseStatus,
    ) {
        let arena = oxc_allocator::Allocator::default();
        let mut builder = Builder::<P, E, D>::default();
        let result = builder.parse(Source::from_str(text, ty, &arena));
        assert_eq!(result.is_none(), status.direct);
        if let Some(ret) = result {
            assert_eq!(ret.diagnostics, status.diagnostics);
            assert_eq!(ret.fatal_error, status.fatal_error);
            assert_eq!(builder.node_count(), 0);
        } else {
            assert_eq!(builder.node_count(), expected.nodes().len());
            if D {
                assert_eq!(builder.storage_bytes(), 0);
                assert_eq!(builder.last(), expected.nodes().last());
            } else {
                assert!(builder.nodes().eq(expected.nodes()));
            }
        }
    }
    check::<0, false, false>(text, ty, expected, status);
    check::<16, false, false>(text, ty, expected, status);
    check::<48, false, false>(text, ty, expected, status);
    check::<0, true, false>(text, ty, expected, status);
    check::<0, false, true>(text, ty, expected, status);
    check::<0, true, true>(text, ty, expected, status);
}
