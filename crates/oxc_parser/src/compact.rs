//! Experimental, source-backed syntax tree for structural queries.
//!
//! One record per Oxc visitor node, in postorder. The tree owns no arena references.
//! Keep the original source for spelling and punctuation. This representation omits
//! decoded values, operator fields, comments, semantic IDs and module records.

use oxc_allocator::Allocator;
use oxc_ast::{AstKind, AstType, ast::Program};
use oxc_ast_visit::Visit;
use oxc_diagnostics::Diagnostics;
use oxc_span::{GetSpan, SourceType, Span};

use crate::{ParseOptions, Parser};

/// A subtree ending at slot `i` occupies `first..=i`. Leaves have `first == i`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Node {
    pub span: Span,
    pub first: u32,
    pub kind: AstType,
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
    /// Parse with the same syntax options as the projection reference.
    pub fn parse(&mut self, arena: &Allocator, text: &str, ty: SourceType) -> ParseStatus {
        let ret = Parser::new(arena, text, ty).with_options(Self::options()).parse();
        if ret.fatal_error {
            self.nodes.clear();
        } else {
            self.project(&ret.program);
        }
        ParseStatus { diagnostics: ret.diagnostics, fatal_error: ret.fatal_error, direct: false }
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
        self.nodes.clear();
        self.open.clear();
        self.nodes.reserve(program.next_node_id.get().min(1 << 22) as usize);
        Projector(self).visit_program(program);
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

struct Projector<'t>(&'t mut CompactTree);

impl<'a> Visit<'a> for Projector<'_> {
    fn enter_node(&mut self, _: AstKind<'a>) {
        self.0.open.push(u32::try_from(self.0.nodes.len()).expect("too many syntax nodes"));
    }

    fn leave_node(&mut self, kind: AstKind<'a>) {
        let first = self.0.open.pop().unwrap();
        self.0.nodes.push(Node { span: kind.span(), first, kind: kind.ty() });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postorder_and_reuse() {
        let mut tree = CompactTree::default();
        let arena = Allocator::default();
        let text = "f(g(x), y);";
        assert!(tree.parse(&arena, text, SourceType::mjs()).diagnostics.is_empty());
        let nodes = tree.nodes();
        let root = nodes.len() - 1;
        assert_eq!(nodes[root].kind, AstType::Program);
        assert_eq!(nodes[root].first, 0);
        let children = tree.children_rev(root - 2).map(|i| nodes[i].span.source_text(text));
        assert!(children.eq(["y", "g(x)", "f"]));
        assert!(tree.parse(&arena, "const =", SourceType::mjs()).fatal_error);
        assert!(tree.nodes().is_empty());
        assert!(!tree.parse(&arena, "", SourceType::mjs()).fatal_error);
        assert_eq!(tree.nodes().len(), 1);
    }
}
