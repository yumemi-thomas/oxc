//! Compare syntax construction and a full postorder scan.
//! cargo run --release -p oxc_parser --features compact --example compact -- file.js file.ts

use std::{env, fs, hint::black_box, time::Instant};

use oxc_allocator::Allocator;
use oxc_ast::{AstKind, AstType};
use oxc_ast_visit::Visit;
use oxc_parser::{Source, compact::CompactTree};
use oxc_span::{GetSpan, SourceType, Span};

#[derive(Default)]
struct Scan(u64);

impl Scan {
    fn record(&mut self, kind: AstType, span: Span) {
        self.0 = self.0.rotate_left(7)
            ^ u64::from(kind as u8)
            ^ (u64::from(span.start) << 32)
            ^ u64::from(span.end);
    }
}

impl<'a> Visit<'a> for Scan {
    fn leave_node(&mut self, node: AstKind<'a>) {
        self.record(node.ty(), node.span());
    }
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CSV timing output and benchmark metadata"
)]
fn main() {
    let inputs: Vec<_> = env::args()
        .skip(1)
        .map(|path| {
            let ty = SourceType::from_path(&path).unwrap();
            (fs::read_to_string(path).unwrap(), ty)
        })
        .collect();
    assert!(!inputs.is_empty(), "supply source file paths");
    let mut arena = Allocator::default();
    let mut tree = CompactTree::default();
    let mut reference = CompactTree::default();
    let mut direct = 0;
    let mut count = 0;
    let mut typed_bytes = 0;
    let mut scratch = 0;
    for (text, ty) in &inputs {
        arena.reset();
        let ret = Source::from_str(text, *ty, &arena).parse_with_options(CompactTree::options());
        assert!(ret.diagnostics.is_empty(), "{:?}", ret.diagnostics);
        reference.project(&ret.program);
        typed_bytes += arena.used_bytes();
        arena.reset();
        let status = tree.parse(Source::from_str(text, *ty, &arena));
        assert!(status.diagnostics.is_empty() && !status.fatal_error);
        assert_eq!(tree.nodes(), reference.nodes());
        direct += usize::from(status.direct);
        count += tree.nodes().len();
        scratch += arena.used_bytes();
    }
    drop(reference);
    eprintln!(
        "files={} direct={direct} nodes={count} typed_arena={typed_bytes} compact_payload={} compact_scratch={scratch} retained_buffer={}",
        inputs.len(),
        count * size_of::<oxc_parser::compact::Node>(),
        tree.storage_bytes()
    );
    println!("round,mode,build_ns,walk_ns");
    for round in 0..=12 {
        let mut expected = None;
        for offset in 0..3 {
            let mode = ["typed", "compact", "hybrid"][(round + offset) % 3];
            let mut build = 0;
            let mut walk = 0;
            let mut scan = Scan::default();
            for (text, ty) in &inputs {
                arena.reset();
                let start = Instant::now();
                let source = Source::from_str(black_box(text), *ty, &arena);
                let typed = match mode {
                    "typed" => Some(source.parse_with_options(CompactTree::options())),
                    "hybrid" => tree.parse_or_typed(source),
                    _ => {
                        black_box(tree.parse(source));
                        None
                    }
                };
                let built = Instant::now();
                if let Some(ret) = black_box(&typed) {
                    scan.visit_program(&ret.program);
                } else {
                    for node in black_box(tree.nodes()) {
                        scan.record(node.kind, node.span);
                    }
                }
                walk += built.elapsed().as_nanos();
                build += (built - start).as_nanos();
            }
            assert_eq!(*expected.get_or_insert(scan.0), scan.0);
            if round != 0 {
                println!("{round},{mode},{build},{walk}");
            }
        }
    }
}
