//! Optional source-order navigation over a postorder tree.

use super::{CompactTree, Node};

/// A circular list of siblings per parent. The index borrows the tree so its
/// links cannot accidentally be used after another parse or projection.
pub struct SiblingIndex<'t> {
    nodes: &'t [Node],
    next: Vec<u32>,
}

impl CompactTree {
    /// Visit the root and then each subtree in source order without recursion.
    pub fn preorder(&self) -> impl Iterator<Item = usize> + '_ {
        let mut pending = Vec::new();
        if let Some(root) = self.nodes.len().checked_sub(1) {
            pending.push(root);
        }
        std::iter::from_fn(move || {
            let index = pending.pop()?;
            pending.extend(self.children_rev(index));
            Some(index)
        })
    }

    /// Spend four bytes per node to iterate children in source order without
    /// allocating a temporary vector per lookup. Construction is linear.
    ///
    /// # Panics
    /// Panics if a child index exceeds the 32-bit node index range.
    pub fn sibling_index(&self) -> SiblingIndex<'_> {
        let mut next = vec![0; self.nodes.len()];
        for parent in 0..self.nodes.len() {
            let mut children = self.children_rev(parent);
            let Some(last) = children.next() else { continue };
            let mut right = last;
            for child in children {
                next[child] = u32::try_from(right).unwrap();
                right = child;
            }
            // The last child always immediately precedes its parent.
            next[last] = u32::try_from(right).unwrap();
        }
        SiblingIndex { nodes: &self.nodes, next }
    }
}

impl SiblingIndex<'_> {
    /// Return the immediate children in source order, or none for an invalid index.
    pub fn children(&self, parent: usize) -> impl Iterator<Item = usize> + '_ {
        let mut cursor = self
            .nodes
            .get(parent)
            .filter(|node| (node.first as usize) < parent)
            .map(|_| self.next[parent - 1] as usize);
        std::iter::from_fn(move || {
            let child = cursor?;
            cursor = (child + 1 != parent).then(|| self.next[child] as usize);
            Some(child)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Source;
    use oxc_allocator::Allocator;
    use oxc_span::SourceType;

    #[test]
    fn sibling_cycles_and_preorder() {
        let mut tree = CompactTree::default();
        assert_eq!(tree.preorder().next(), None);
        let arena = Allocator::default();
        let text = "a(b(c), d, e(f, g));";
        let status = tree.parse(Source::from_str(text, SourceType::mjs(), &arena));
        assert!(status.direct);
        let index = tree.sibling_index();
        assert_eq!(index.children(usize::MAX).next(), None);
        for parent in 0..tree.nodes.len() {
            let mut expected: Vec<_> = tree.children_rev(parent).collect();
            expected.reverse();
            assert!(index.children(parent).eq(expected));
        }
        let names = tree.preorder().filter_map(|i| {
            let node = tree.nodes[i];
            (node.kind == oxc_ast::AstType::IdentifierReference)
                .then(|| node.span.source_text(text))
        });
        assert!(names.eq(["a", "b", "c", "d", "e", "f", "g"]));
        assert_eq!(tree.preorder().count(), tree.nodes.len());
    }
}
