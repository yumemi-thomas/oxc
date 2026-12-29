//! Compare syntax construction and a full postorder scan.
//! cargo run --release -p oxc_parser --features compact --example compact -- file.js file.ts

use std::{env, fs, hint::black_box, time::Instant};

use oxc_allocator::Allocator;
use oxc_ast::{AstKind, AstType};
use oxc_ast_visit::Visit;
use oxc_parser::{Parser, compact::CompactTree};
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
        let ret = Parser::new(&arena, text, *ty).with_options(CompactTree::options()).parse();
        assert!(ret.diagnostics.is_empty(), "{:?}", ret.diagnostics);
        reference.project(&ret.program);
        typed_bytes += arena.used_bytes();
        arena.reset();
        let status = tree.parse(&arena, text, *ty);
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
        for compact in [round % 2 == 0, round % 2 != 0] {
            let mut build = 0;
            let mut walk = 0;
            let mut scan = Scan::default();
            for (text, ty) in &inputs {
                arena.reset();
                let start = Instant::now();
                if compact {
                    let status = tree.parse(&arena, black_box(text), *ty);
                    black_box(&status);
                    let built = Instant::now();
                    for node in black_box(tree.nodes()) {
                        scan.record(node.kind, node.span);
                    }
                    walk += built.elapsed().as_nanos();
                    build += (built - start).as_nanos();
                } else {
                    let ret = Parser::new(&arena, black_box(text), *ty)
                        .with_options(CompactTree::options())
                        .parse();
                    black_box(&ret);
                    let built = Instant::now();
                    scan.visit_program(&ret.program);
                    walk += built.elapsed().as_nanos();
                    build += (built - start).as_nanos();
                }
            }
            assert_eq!(*expected.get_or_insert(scan.0), scan.0);
            if round != 0 {
                let mode = if compact { "compact" } else { "typed" };
                println!("{round},{mode},{build},{walk}");
            }
        }
    }
}
