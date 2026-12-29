//! Experimental, source-backed syntax tree for structural queries.
//!
//! One record per Oxc visitor node, in postorder. The tree owns no arena references.
//! Keep the original source for spelling and punctuation. This representation omits
//! decoded values, comments, semantic IDs and module records.

#[cfg(feature = "benchmarking")]
#[doc(hidden)]
pub mod ablation;
mod direct;
mod literals;
mod traversal;
pub use literals::{Literal, LiteralView};
pub use traversal::SiblingIndex;

use oxc_ast::{AstKind, AstType, ast::Program};
use oxc_ast_visit::Visit;
use oxc_diagnostics::Diagnostics;
use oxc_span::{GetSpan, Span};
use oxc_syntax::operator::{
    AssignmentOperator, BinaryOperator, LogicalOperator, UnaryOperator, UpdateOperator,
};

use crate::{
    NoTokensParserConfig, ParseOptions, ParserReturn, Source, ValidSource, invalid_parser_return,
};

/// Operator metadata occupies two bytes of the compact record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Operator {
    None,
    Binary(BinaryOperator),
    Logical(LogicalOperator),
    Unary(UnaryOperator),
    Assignment(AssignmentOperator),
    Prefix(UpdateOperator),
    Postfix(UpdateOperator),
}

/// A subtree ending at slot `i` occupies `first..=i`. Leaves have `first == i`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Node {
    pub span: Span,
    pub first: u32,
    pub kind: AstType,
    pub operator: Operator,
    /// Whether this particular call or member access uses `?.`.
    pub optional: bool,
}

const _: () = assert!(size_of::<Node>() == 16);

/// Reusable storage. Node indices are local to the most recent parse.
#[derive(Default)]
pub struct CompactTree {
    nodes: Vec<Node>,
    open: Vec<u32>,
}

/// Diagnostics for the current tree. A fatal error leaves the tree empty.
#[derive(Debug)]
pub struct ParseStatus {
    pub diagnostics: Diagnostics,
    pub fatal_error: bool,
    pub direct: bool,
}

impl CompactTree {
    /// Emit simple declarations, data literals, member accesses and calls directly.
    /// On other inputs, project the typed syntax tree, preserving parser diagnostics.
    pub fn parse(&mut self, source: Source<'_>) -> ParseStatus {
        let Some(ret) = self.parse_or_typed(source) else {
            return ParseStatus {
                diagnostics: Diagnostics::new(),
                fatal_error: false,
                direct: true,
            };
        };
        if !ret.fatal_error {
            self.project(&ret.program);
        }
        ParseStatus { diagnostics: ret.diagnostics, fatal_error: ret.fatal_error, direct: false }
    }

    /// For consumers able to traverse either layout. Returns `None` on direct success,
    /// with the compact nodes available through [`Self::nodes`]. Otherwise returns
    /// the typed parse result and leaves no partial compact nodes.
    pub fn parse_or_typed<'a>(&mut self, source: Source<'a>) -> Option<ParserReturn<'a>> {
        self.nodes.clear();
        let arena = source.allocator();
        let ty = source.source_type();
        let source = match ValidSource::new(source) {
            Ok(source) => source,
            Err(error) => return Some(invalid_parser_return(error, ty, arena, false)),
        };
        if direct::parse(&mut self.nodes, &source) {
            return None;
        }
        self.nodes.clear();
        Some(Source::parse_valid_source(source, Self::options(), NoTokensParserConfig))
    }

    /// Syntax-only options for comparing against the typed parser.
    pub fn options() -> ParseOptions {
        ParseOptions {
            enable_ident_hashes: false,
            build_module_record: false,
            ..ParseOptions::default()
        }
    }

    /// Replace the tree with a structural snapshot of an existing program.
    pub fn project(&mut self, program: &Program<'_>) {
        self.project_with(program, |_, _| {});
    }

    fn project_with<'a>(&mut self, program: &Program<'a>, record: impl FnMut(usize, AstKind<'a>)) {
        self.nodes.clear();
        self.open.clear();
        self.nodes.reserve(program.next_node_id.get().min(1 << 22) as usize);
        Projector(self, record).visit_program(program);
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Iterate immediate children from right to left, skipping whole subtrees.
    pub fn children_rev(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        let first = self.nodes.get(index).map_or(index, |node| node.first as usize);
        let mut cursor = index;
        std::iter::from_fn(move || {
            if cursor <= first {
                return None;
            }
            let child = cursor - 1;
            cursor = self.nodes[child].first as usize;
            Some(child)
        })
    }

    /// Heap capacity retained across parses, excluding the caller's arena and source.
    pub fn storage_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<Node>() + self.open.capacity() * size_of::<u32>()
    }
}

struct Projector<'t, F>(&'t mut CompactTree, F);

impl<'a, F: FnMut(usize, AstKind<'a>)> Visit<'a> for Projector<'_, F> {
    fn enter_node(&mut self, _: AstKind<'a>) {
        self.0.open.push(u32::try_from(self.0.nodes.len()).expect("too many syntax nodes"));
    }

    fn leave_node(&mut self, kind: AstKind<'a>) {
        (self.1)(self.0.nodes.len(), kind);
        let first = self.0.open.pop().unwrap();
        let operator = match kind {
            AstKind::BinaryExpression(e) => Operator::Binary(e.operator),
            AstKind::UnaryExpression(e) => Operator::Unary(e.operator),
            AstKind::LogicalExpression(e) => Operator::Logical(e.operator),
            AstKind::AssignmentExpression(e) => Operator::Assignment(e.operator),
            AstKind::UpdateExpression(e) if e.prefix => Operator::Prefix(e.operator),
            AstKind::UpdateExpression(e) => Operator::Postfix(e.operator),
            _ => Operator::None,
        };
        let optional = match kind {
            AstKind::CallExpression(e) => e.optional,
            AstKind::StaticMemberExpression(e) => e.optional,
            AstKind::ComputedMemberExpression(e) => e.optional,
            AstKind::PrivateFieldExpression(e) => e.optional,
            _ => false,
        };
        self.0.nodes.push(Node { span: kind.span(), first, kind: kind.ty(), operator, optional });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxc_allocator::Allocator;
    use oxc_span::SourceType;

    #[test]
    fn postorder_and_reuse() {
        let mut tree = CompactTree::default();
        let arena = Allocator::default();
        let text = "f(g(x), y);";
        assert!(
            tree.parse(Source::from_str(text, SourceType::mjs(), &arena)).diagnostics.is_empty()
        );
        let nodes = tree.nodes();
        let root = nodes.len() - 1;
        assert_eq!(nodes[root].kind, AstType::Program);
        assert_eq!(nodes[root].first, 0);
        let children = tree.children_rev(root - 2).map(|i| nodes[i].span.source_text(text));
        assert!(children.eq(["y", "g(x)", "f"]));
        assert!(tree.parse(Source::from_str("const =", SourceType::mjs(), &arena)).fatal_error);
        assert_eq!(tree.nodes(), []);
        assert!(!tree.parse(Source::from_str("", SourceType::mjs(), &arena)).fatal_error);
        assert_eq!(tree.nodes().len(), 1);
    }

    fn compare(text: &str, ty: SourceType) -> bool {
        let arena = Allocator::default();
        let mut actual = CompactTree::default();
        let mut expected = CompactTree::default();
        let status = actual.parse(Source::from_str(text, ty, &arena));
        let ret = Source::from_str(text, ty, &arena).parse_with_options(CompactTree::options());
        assert_eq!(status.fatal_error, ret.fatal_error, "{text}");
        assert_eq!(status.diagnostics, ret.diagnostics, "{text}");
        if !ret.fatal_error {
            expected.project(&ret.program);
        }
        assert_eq!(actual.nodes(), expected.nodes(), "{text}");
        #[cfg(feature = "benchmarking")]
        super::ablation::verify(text, ty, &expected, &status);
        status.direct
    }

    #[test]
    fn direct_matches_typed_visitor() {
        for text in [
            "  f(x, g(y,), this.a[b]);  ",
            "const x = [{ default: true, key: null }, 42, 3.5];",
            "export const x = {a: 0, b: '東京'};",
            r#"export default {"x": ["\n", "🍓", false,],};"#,
            "let π = (f(x)); π.value();",
            "var v = []; v[1](2).x;",
        ] {
            for ty in [SourceType::mjs(), SourceType::ts(), SourceType::tsx()] {
                assert!(compare(text, ty), "{text}");
            }
        }
    }

    #[test]
    fn fallback_discards_partial_nodes_and_preserves_errors() {
        for text in [
            "f(x); const y = ;",
            "f(/* unfinished",
            "x => { return x;",
            "const x: string = 'a';",
            "f(); const el = <Tag />;",
            "f('unterminated",
            "export default { a: ];",
            "const x = /a/gg;",
            "const x = [,,];",
        ] {
            assert!(!compare(text, SourceType::tsx()), "{text}");
        }
        let nested = format!("const x = {}0{};", "[".repeat(65), "]".repeat(65));
        assert!(!compare(&nested, SourceType::mjs()));
    }

    #[test]
    fn truncated_inputs_match_typed_parser() {
        for text in ["const x = [{a: 12.3}, true];", "export default f(x.y[2], 'あ');"] {
            for (end, _) in text.char_indices() {
                compare(&text[..end], SourceType::mjs());
            }
        }
    }

    #[test]
    fn ambiguous_tokens_match_or_fall_back() {
        for expr in [
            "08",
            "01",
            "0.5",
            "1.",
            "1_2",
            "1__2",
            "1.2e3",
            "1..toString()",
            r"'\8'",
            r"'\xZ1'",
            r"'\uD800'",
            r"\u0061",
            r"\u0069f",
            "a.b",
            "a.let",
            "a.default",
            "f(x,)",
            "f(x,,)",
            "({__proto__:0,__proto__:1})",
            "{get:0, set:1, true:2, null:3}",
            "f(// comment\nx)",
            "f(π)",
            "x?.y",
        ] {
            for ty in [SourceType::mjs(), SourceType::ts(), SourceType::script()] {
                compare(&format!("const x = {expr};"), ty);
            }
        }
    }

    #[test]
    fn typed_fallback_clears_direct_prefix() {
        let arena = Allocator::default();
        let mut tree = CompactTree::default();
        let ty = SourceType::mjs();
        assert!(tree.parse_or_typed(Source::from_str("f();", ty, &arena)).is_none());
        let result = tree.parse_or_typed(Source::from_str("f(); if (x) g();", ty, &arena)).unwrap();
        assert_eq!(result.program.body.len(), 2);
        assert_eq!(tree.nodes(), []);
        let invalid = tree.parse(Source::from_bytes(&[0xff], ty, &arena));
        assert!(invalid.fatal_error);
        assert_eq!(tree.nodes(), []);
    }

    #[test]
    fn functions_and_blocks() {
        for text in [
            "function f(a, b,) { let c, d = a; return d + b }",
            "export function f() { return }",
            "export default function () { function g() {} return g() }",
            "const f = function named(x) { return x };",
            "f(() => { let x; x = 1; return x; });",
            "const f = ( x ) => x * 2;",
            "const g = (a, b,) => () => { return a + b; };",
            "const h = x => { return\nfoo() };",
            "const v = (x).method((y));",
        ] {
            for ty in [SourceType::mjs(), SourceType::ts(), SourceType::tsx()] {
                assert!(compare(text, ty), "{text}");
                for (end, _) in text.char_indices() {
                    compare(&text[..end], ty);
                }
            }
        }
        for text in [
            "return 1",
            "function () {}",
            "function f(a,,) {}",
            "const x;",
            "const f = ()",
            "f((a,b))",
            "f((a + b) => b)",
            "x = (a)\n=> a",
            "x => { import 'x'; }",
        ] {
            assert!(!compare(text, SourceType::mjs()), "{text}");
        }
        let nested = format!("{}{}", "function f() {".repeat(65), "}".repeat(65));
        assert!(!compare(&nested, SourceType::mjs()));
    }

    #[test]
    fn regex_and_division() {
        for text in [
            r"const re = /[/]a\\d+/gi;",
            r"export default { re: /a\/b/, other: /=x/ };",
            "x /= /abc/.test(y) ? a / b : c;",
            "const a = /a/ / /b/.exec(x);",
        ] {
            assert!(compare(text, SourceType::mjs()), "{text}");
            for (end, _) in text.char_indices() {
                compare(&text[..end], SourceType::mjs());
            }
        }
        for text in ["const x = /a/gg", "const x = /[a/", "const x = /a/z", "x = /a\nb/"] {
            assert!(!compare(text, SourceType::mjs()), "{text}");
        }
    }

    #[test]
    fn module_declarations() {
        for text in [
            "import 'side';",
            "import X, { y, z as w, default as d, } from 'pkg';",
            "import * as api from 'api'\napi.run(/* comment */ 42)",
            "import type { Item } from 'types';",
            "export * from 'pkg';",
            "export { x, y as default } from 'm';",
            "export { x, y as z };",
            "export {};",
            "/* header */ export default { x: 1 } // trailing",
            "const x = 1\nconst y = x\n; y\n(x)",
        ] {
            assert!(compare(text, SourceType::ts()), "{text}");
            for (end, _) in text.char_indices() {
                compare(&text[..end], SourceType::ts());
            }
        }
        for text in [
            "import {default} from 'x'",
            "import X, from 'x'",
            "export {if}",
            "import 'x' with {}",
            "import x from 'x' export {}",
        ] {
            assert!(!compare(text, SourceType::mjs()), "{text}");
        }
        assert!(!compare("import 'pkg'", SourceType::script()));
    }

    #[test]
    fn operators_and_associativity() {
        for text in [
            "x = a + b * c / d - e;",
            "module.exports = ok ? a.b * (x + 3) - y : f(x || z);",
            "x = y = a ** b ** c;",
            "const x = !a || b && c ? -d : e ? f : g;",
            "obj[k] += (a ?? b) && typeof x === 'string';",
            "a.b = f(x + 2, void 0);",
            "a = b ? c = x : d = y;",
        ] {
            assert!(compare(text, SourceType::mjs()), "{text}");
        }
        for text in ["a ?? b || c", "a && b ?? c", "x = -a ** b", "f() = 1", "a + ;", "a ? b"] {
            assert!(!compare(text, SourceType::mjs()), "{text}");
        }
        assert!(!compare("f<T>(x);", SourceType::ts()));
    }

    #[test]
    fn arrow_parameter_and_optional_segments() {
        for text in [
            "x => x + 1;",
            "const fn1 = x => y => x * y;",
            "xs.map(x => x?.tag ?? null);",
            "var result = config?.items?.[i]?.load?.(x) ?? fallback;",
            "a?.b.c(d)[i].return;",
            "a?.(x).π?.default();",
            "const x = (a?.b).c;",
        ] {
            assert!(compare(text, SourceType::mjs()), "{text}");
        }
        for text in ["a?.b = x", "a?.", "x\n=> x", "x => {", "x.y => z", "a?.[i"] {
            assert!(!compare(text, SourceType::mjs()), "{text}");
        }
    }

    #[test]
    fn operator_pairs_match_typed_precedence_and_recovery() {
        let operators = [
            "+",
            "-",
            "*",
            "/",
            "%",
            "**",
            "<<",
            ">>",
            ">>>",
            "==",
            "===",
            "!=",
            "!==",
            "<",
            "<=",
            ">",
            ">=",
            "in",
            "instanceof",
            "&",
            "|",
            "^",
            "&&",
            "||",
            "??",
            "=",
            "+=",
            "&&=",
            "??=",
        ];
        for left in operators {
            for right in operators {
                let text = format!("const v = a {left} b {right} c;");
                compare(&text, SourceType::mjs());
            }
        }
    }
}
