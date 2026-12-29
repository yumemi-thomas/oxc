//! Source-bound literal access. Typed fallback already decoded its values, so
//! retain only numbers and strings whose cooked text differs from the source.

use oxc_allocator::Allocator;
use oxc_ast::{AstKind, AstType, ast::Expression};
use oxc_diagnostics::Diagnostics;
use oxc_span::SourceType;
use oxc_str::JSStr;

use super::CompactTree;
use crate::{
    Kind, Source,
    lexer::{parse_float, parse_int},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Literal<'a> {
    Number(f64),
    String(JSStr<'a>),
    Boolean(bool),
    Null,
}

#[derive(Default)]
struct Group {
    bits: u64,
    base: usize,
}

#[derive(Default)]
struct Values<'a> {
    groups: Vec<Group>,
    slots: Vec<Literal<'a>>,
}

impl<'a> Values<'a> {
    fn record(&mut self, index: usize, kind: AstKind<'a>) {
        let value = match kind {
            AstKind::NumericLiteral(n) => Literal::Number(n.value),
            AstKind::StringLiteral(s) => {
                if let Some(raw) = s.raw
                    && raw.as_str().get(1..raw.len().saturating_sub(1)) == s.value.as_str()
                {
                    return;
                }
                Literal::String(s.value)
            }
            _ => return,
        };
        let group = index / 64;
        if self.groups.len() <= group {
            self.groups.resize_with(group + 1, || Group { bits: 0, base: self.slots.len() });
        }
        self.groups[group].bits |= 1 << (index % 64);
        self.slots.push(value);
    }

    fn get(&self, index: usize) -> Option<Literal<'a>> {
        let group = self.groups.get(index / 64)?;
        let bit = 1u64 << (index % 64);
        if group.bits & bit == 0 {
            return None;
        }
        let rank = (group.bits & (bit - 1)).count_ones() as usize;
        self.slots.get(group.base + rank).copied()
    }
}

/// A read-only snapshot. Holding this view prevents reusing the tree or arena
/// while looking up values, and keeps the corresponding input alive.
pub struct LiteralView<'a> {
    tree: &'a CompactTree,
    text: &'a str,
    values: Values<'a>,
    direct: bool,
}

impl CompactTree {
    /// Parse a snapshot with access to strings, numbers, booleans and null.
    ///
    /// # Errors
    /// Returns the parser diagnostics if the input cannot be parsed cleanly.
    pub fn parse_with_literals<'a>(
        &'a mut self,
        text: &'a str,
        ty: SourceType,
        arena: &'a Allocator,
    ) -> Result<LiteralView<'a>, Diagnostics> {
        let mut values = Values::default();
        let typed = self.parse_or_typed(Source::from_str(text, ty, arena));
        let direct = typed.is_none();
        if let Some(ret) = typed {
            if ret.fatal_error || !ret.diagnostics.is_empty() {
                return Err(ret.diagnostics);
            }
            self.project_with(&ret.program, |i, kind| values.record(i, kind));
        }
        Ok(LiteralView { tree: self, text, values, direct })
    }
}

impl LiteralView<'_> {
    pub fn tree(&self) -> &CompactTree {
        self.tree
    }

    pub fn raw(&self, index: usize) -> Option<&str> {
        let span = self.tree.nodes.get(index)?.span;
        self.text.get(span.start as usize..span.end as usize)
    }

    /// Look up a literal without scanning other nodes. For direct parses only
    /// escaped text needs temporary storage. Reset scratch between batches.
    pub fn literal<'s>(&'s self, index: usize, scratch: &'s Allocator) -> Option<Literal<'s>> {
        let node = self.tree.nodes.get(index)?;
        match node.kind {
            AstType::BooleanLiteral => Some(Literal::Boolean(self.raw(index)? == "true")),
            AstType::NullLiteral => Some(Literal::Null),
            AstType::NumericLiteral if self.direct => {
                // The direct grammar accepts only decimal integers and floats.
                let raw = self.raw(index)?;
                let separator = raw.contains('_');
                let number = if raw.contains('.') {
                    parse_float(raw, separator)
                } else {
                    parse_int(raw, Kind::Decimal, separator)
                };
                Some(Literal::Number(number.ok()?))
            }
            AstType::NumericLiteral => self.values.get(index),
            AstType::StringLiteral => {
                if let Some(value) = self.values.get(index) {
                    return Some(value);
                }
                let raw = self.raw(index)?;
                let body = raw.get(1..raw.len().checked_sub(1)?)?;
                if self.direct && body.contains('\\') {
                    // Reuse Oxc's string handling, including lone surrogates.
                    let source = Source::from_str(raw, SourceType::script(), scratch);
                    let Expression::StringLiteral(s) = source.parse_expression().ok()? else {
                        return None;
                    };
                    return Some(Literal::String(s.value));
                }
                Some(Literal::String(JSStr::from(body)))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_match_across_fallback_and_group_boundaries() {
        let mut tree = CompactTree::default();
        let arena = Allocator::default();
        let scratch = Allocator::default();
        for prefix in ["", "/* force typed fallback */"] {
            let text = format!(
                r#"{prefix}const a = [{}"a\nb", "🐈", true, false, null, 1_000, 2.5];"#,
                "0,".repeat(130)
            );
            let view = tree.parse_with_literals(&text, SourceType::mjs(), &arena).unwrap();
            assert_eq!(view.direct, prefix.is_empty());
            let values: Vec<_> =
                (0..view.tree().nodes().len()).filter_map(|i| view.literal(i, &scratch)).collect();
            assert_eq!(values.len(), 137);
            assert_eq!(&values[..130], &[Literal::Number(0.0); 130]);
            assert_eq!(
                &values[130..],
                &[
                    Literal::String("a\nb".into()),
                    Literal::String("🐈".into()),
                    Literal::Boolean(true),
                    Literal::Boolean(false),
                    Literal::Null,
                    Literal::Number(1000.0),
                    Literal::Number(2.5)
                ]
            );
            assert_eq!(view.literal(usize::MAX, &scratch), None);
        }
    }
}
