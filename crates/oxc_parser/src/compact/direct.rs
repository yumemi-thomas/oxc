//! Small, deliberately conservative recognizer. A miss discards the entire attempt.
//! All tokenization goes through Oxc, including string escapes and Unicode names.

use oxc_ast::AstType as A;
use oxc_data_structures::brands::{BrandOrigin, BrandScope};
use oxc_span::Span;

use super::Node;
use crate::{Kind as K, Lexer, Token, ValidSource, config::NoTokensLexerConfig};

pub(super) fn parse<'a>(nodes: &mut Vec<Node>, source: &ValidSource<'a>) -> bool {
    let ty = source.source_type();
    if ty.is_typescript_definition() {
        return false;
    }
    BrandOrigin::scope_within(|origin, _: BrandScope<'_, 'a>| {
        let mut lexer = Lexer::new(source, NoTokensLexerConfig, origin);
        let token = lexer.first_token();
        let mut p = Direct { lexer, token, nodes, end: 0 };
        p.program(ty.is_module() || ty.is_unambiguous()).is_some()
            && p.lexer.errors.is_empty()
            && p.lexer.deferred_module_errors.is_empty()
            && p.lexer.trivia_builder.comments.is_empty()
    })
}

struct Direct<'a, 't> {
    lexer: Lexer<'a, NoTokensLexerConfig>,
    token: Token,
    nodes: &'t mut Vec<Node>,
    end: u32,
}

impl Direct<'_, '_> {
    fn mark(&self) -> Option<u32> {
        u32::try_from(self.nodes.len()).ok()
    }

    fn close(&mut self, first: u32, start: u32, kind: A) {
        self.nodes.push(Node { span: Span::new(start, self.end), first, kind });
    }

    fn bump(&mut self) -> Option<()> {
        if self.token.escaped() && self.token.kind() != K::Str {
            return None;
        }
        self.end = self.token.end();
        self.token = self.lexer.next_token();
        Some(())
    }

    fn expect(&mut self, kind: K) -> Option<()> {
        if self.token.kind() != kind {
            return None;
        }
        self.bump()
    }

    fn leaf(&mut self, kind: A) -> Option<()> {
        let first = self.mark()?;
        let start = self.token.start();
        self.bump()?;
        self.close(first, start, kind);
        Some(())
    }

    fn program(&mut self, module: bool) -> Option<()> {
        while self.token.kind() != K::Eof {
            let first = self.mark()?;
            let start = self.token.start();
            let export = module && self.token.kind() == K::Export;
            if export {
                self.bump()?;
            }
            let decl_start = self.token.start();
            let kind = match self.token.kind() {
                K::Const | K::Var | K::Let => {
                    self.bump()?;
                    let binding = self.token.start();
                    if self.token.kind() != K::Ident {
                        return None;
                    }
                    self.leaf(A::BindingIdentifier)?;
                    self.expect(K::Eq)?;
                    self.expr(0)?;
                    self.close(first, binding, A::VariableDeclarator);
                    A::VariableDeclaration
                }
                K::Default if export => {
                    self.bump()?;
                    self.expr(0)?;
                    A::ExportDefaultDeclaration
                }
                K::Ident | K::This if !export => {
                    self.expr(0)?;
                    A::ExpressionStatement
                }
                _ => return None,
            };
            if self.token.kind() != K::Eof {
                self.expect(K::Semicolon)?;
            }
            if export && kind == A::VariableDeclaration {
                self.close(first, decl_start, kind);
                self.close(first, start, A::ExportDeclaration);
            } else {
                self.close(first, start, kind);
            }
        }
        self.end = self.token.end();
        self.close(0, 0, A::Program);
        Some(())
    }

    fn expr(&mut self, depth: u32) -> Option<()> {
        if depth >= 64 {
            return None;
        }
        let first = self.mark()?;
        let start = self.token.start();
        match self.token.kind() {
            K::Ident => self.leaf(A::IdentifierReference)?,
            K::This => self.leaf(A::ThisExpression)?,
            K::Str => self.leaf(A::StringLiteral)?,
            K::True | K::False => self.leaf(A::BooleanLiteral)?,
            K::Null => self.leaf(A::NullLiteral)?,
            K::Decimal | K::Float => self.leaf(A::NumericLiteral)?,
            K::LBrack => {
                self.list(K::RBrack, depth)?;
                self.close(first, start, A::ArrayExpression);
            }
            K::LCurly => {
                self.list(K::RCurly, depth)?;
                self.close(first, start, A::ObjectExpression);
            }
            K::LParen => {
                self.bump()?;
                self.expr(depth + 1)?;
                self.expect(K::RParen)?;
                self.close(first, start, A::ParenthesizedExpression);
            }
            _ => return None,
        }
        loop {
            match self.token.kind() {
                K::Dot => {
                    self.bump()?;
                    if !self.token.kind().is_identifier_name() {
                        return None;
                    }
                    self.leaf(A::IdentifierName)?;
                    self.close(first, start, A::StaticMemberExpression);
                }
                K::LParen => {
                    self.list(K::RParen, depth)?;
                    self.close(first, start, A::CallExpression);
                }
                K::LBrack => {
                    self.bump()?;
                    self.expr(depth + 1)?;
                    self.expect(K::RBrack)?;
                    self.close(first, start, A::ComputedMemberExpression);
                }
                _ => return Some(()),
            }
        }
    }

    fn list(&mut self, close: K, depth: u32) -> Option<()> {
        self.bump()?;
        while self.token.kind() != close {
            if close == K::RCurly {
                let first = self.mark()?;
                let start = self.token.start();
                match self.token.kind() {
                    K::Str => self.leaf(A::StringLiteral)?,
                    kind if kind.is_identifier_name() => self.leaf(A::IdentifierName)?,
                    _ => return None,
                }
                self.expect(K::Colon)?;
                self.expr(depth + 1)?;
                self.close(first, start, A::ObjectProperty);
            } else {
                self.expr(depth + 1)?;
            }
            if self.token.kind() != K::Comma {
                break;
            }
            self.bump()?;
        }
        self.expect(close)
    }
}
