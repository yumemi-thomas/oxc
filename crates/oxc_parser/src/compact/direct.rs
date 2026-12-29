//! Small, deliberately conservative recognizer. A miss discards the entire attempt.
//! All tokenization goes through Oxc, including string escapes and Unicode names.

use oxc_ast::AstType as A;
use oxc_data_structures::brands::{BrandOrigin, BrandScope};
use oxc_span::Span;

use super::{Node, Operator};
use crate::js::operator::{
    kind_to_precedence, map_assignment_operator, map_binary_operator, map_logical_operator,
    map_unary_operator,
};
use crate::{Kind as K, Lexer, Token, ValidSource, config::NoTokensLexerConfig};
use oxc_syntax::{operator::LogicalOperator, precedence::Precedence as P};

/// The recognizer needs the previous node for grammar decisions, even
/// when benchmarking without a retained syntax tree.
pub(super) trait Output {
    fn len(&self) -> usize;
    fn push(&mut self, node: Node);
    fn last(&self) -> Option<&Node>;
    fn last_mut(&mut self) -> Option<&mut Node>;
    fn local_exports(&mut self, first: usize);
    fn literal(&mut self, _lexer: &Lexer<'_, NoTokensLexerConfig>, _token: Token) {}
}

impl Output for Vec<Node> {
    fn len(&self) -> usize {
        Self::len(self)
    }
    fn push(&mut self, node: Node) {
        Self::push(self, node);
    }
    fn last(&self) -> Option<&Node> {
        self.as_slice().last()
    }
    fn last_mut(&mut self) -> Option<&mut Node> {
        self.as_mut_slice().last_mut()
    }
    fn local_exports(&mut self, first: usize) {
        for i in first..self.len() {
            if self[i].kind == A::ExportSpecifier {
                let local = self[i].first as usize;
                self[local].kind = A::IdentifierReference;
            }
        }
    }
}

pub(super) fn parse<'a>(nodes: &mut impl Output, source: &ValidSource<'a>) -> bool {
    let ty = source.source_type();
    if ty.is_typescript_definition() {
        return false;
    }
    BrandOrigin::scope_within(|origin, _: BrandScope<'_, 'a>| {
        let mut lexer = Lexer::new(source, NoTokensLexerConfig, origin);
        let token = lexer.first_token();
        let mut p = Direct { lexer, token, nodes, end: 0, typescript: ty.is_typescript() };
        p.program(ty.is_module() || ty.is_unambiguous()).is_some()
            && p.lexer.errors.is_empty()
            && p.lexer.deferred_module_errors.is_empty()
    })
}

struct Direct<'a, 't, O> {
    lexer: Lexer<'a, NoTokensLexerConfig>,
    token: Token,
    nodes: &'t mut O,
    end: u32,
    typescript: bool,
}

impl<O: Output> Direct<'_, '_, O> {
    fn mark(&self) -> Option<u32> {
        u32::try_from(self.nodes.len()).ok()
    }

    fn close(&mut self, first: u32, start: u32, kind: A) {
        self.emit(first, start, kind, Operator::None);
    }

    fn emit(&mut self, first: u32, start: u32, kind: A, operator: Operator) {
        self.nodes.push(Node {
            span: Span::new(start, self.end),
            first,
            kind,
            operator,
            optional: false,
        });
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
        if matches!(kind, A::StringLiteral | A::NumericLiteral) {
            self.nodes.literal(&self.lexer, self.token);
        }
        let first = self.mark()?;
        let start = self.token.start();
        self.bump()?;
        self.close(first, start, kind);
        Some(())
    }

    fn binding(&mut self) -> Option<()> {
        if self.token.kind() != K::Ident {
            return None;
        }
        self.leaf(A::BindingIdentifier)
    }

    fn module_source(&mut self) -> Option<()> {
        if self.token.kind() != K::Str || self.token.escaped() {
            return None;
        }
        self.leaf(A::StringLiteral)
    }

    fn import(&mut self) -> Option<()> {
        self.bump()?;
        if self.token.kind() == K::Str {
            return self.module_source();
        }
        if self.typescript && self.token.kind() == K::Type {
            self.bump()?;
            if !matches!(self.token.kind(), K::LCurly | K::Star) {
                return None;
            }
        }
        if self.token.kind() == K::Ident {
            let first = self.mark()?;
            let start = self.token.start();
            self.binding()?;
            self.close(first, start, A::ImportDefaultSpecifier);
            if self.token.kind() == K::From {
                self.bump()?;
                return self.module_source();
            }
            self.expect(K::Comma)?;
        }
        if self.token.kind() == K::Star {
            let first = self.mark()?;
            let start = self.token.start();
            self.bump()?;
            self.expect(K::As)?;
            self.binding()?;
            self.close(first, start, A::ImportNamespaceSpecifier);
        } else {
            self.specifiers(true)?;
        }
        self.expect(K::From)?;
        self.module_source()
    }

    fn specifiers(&mut self, import: bool) -> Option<()> {
        self.expect(K::LCurly)?;
        while self.token.kind() != K::RCurly {
            let first = self.mark()?;
            let start = self.token.start();
            let name = self.token.kind();
            if name != K::Ident && !(import && name == K::Default) {
                return None;
            }
            self.leaf(A::IdentifierName)?;
            if self.token.kind() == K::As {
                self.bump()?;
                if import {
                    self.binding()?;
                } else if self.token.kind().is_identifier_name() {
                    self.leaf(A::IdentifierName)?;
                } else {
                    return None;
                }
            } else {
                if name != K::Ident {
                    return None;
                }
                // Shorthand still visits both the imported and local names.
                self.close(
                    self.mark()?,
                    start,
                    if import { A::BindingIdentifier } else { A::IdentifierName },
                );
            }
            self.close(first, start, if import { A::ImportSpecifier } else { A::ExportSpecifier });
            if self.token.kind() != K::Comma {
                break;
            }
            self.bump()?;
        }
        self.expect(K::RCurly)
    }

    fn exports(&mut self, first: u32) -> Option<A> {
        if self.token.kind() == K::Star {
            self.bump()?;
            self.expect(K::From)?;
            self.module_source()?;
            return Some(A::ExportAllDeclaration);
        }
        self.specifiers(false)?;
        if self.token.kind() == K::From {
            self.bump()?;
            self.module_source()?;
            return Some(A::ExportFromDeclaration);
        }
        // Only local exports reference a binding. Re-exports keep both names.
        self.nodes.local_exports(first as usize);
        Some(A::ExportNamedDeclaration)
    }

    fn program(&mut self, module: bool) -> Option<()> {
        self.statements(module, 0)?;
        self.end = self.token.end();
        self.close(0, 0, A::Program);
        Some(())
    }

    fn statements(&mut self, module: bool, depth: u32) -> Option<()> {
        while self.token.kind() != K::Eof {
            if depth != 0 && self.token.kind() == K::RCurly {
                break;
            }
            let first = self.mark()?;
            let start = self.token.start();
            let export = module && self.token.kind() == K::Export;
            if export {
                self.bump()?;
            }
            let decl_start = self.token.start();
            let kind = match self.token.kind() {
                K::Import if module && !export => {
                    self.import()?;
                    A::ImportDeclaration
                }
                K::LCurly | K::Star if export => self.exports(first)?,
                K::Function => {
                    self.function(depth, true)?;
                    if export {
                        self.close(first, start, A::ExportDeclaration);
                    }
                    continue;
                }
                K::Return if depth != 0 => {
                    self.bump()?;
                    if !self.token.is_on_new_line()
                        && !matches!(self.token.kind(), K::RCurly | K::Semicolon)
                    {
                        self.expr(depth)?;
                    }
                    A::ReturnStatement
                }
                K::Const | K::Var | K::Let => {
                    let required = self.token.kind() == K::Const;
                    self.bump()?;
                    loop {
                        let item = self.mark()?;
                        let binding = self.token.start();
                        self.binding()?;
                        if self.token.kind() == K::Eq {
                            self.bump()?;
                            self.expr(depth)?;
                        } else if required {
                            return None;
                        }
                        self.close(item, binding, A::VariableDeclarator);
                        if self.token.kind() != K::Comma {
                            break;
                        }
                        self.bump()?;
                    }
                    A::VariableDeclaration
                }
                K::Default if export => {
                    self.bump()?;
                    if self.token.kind() == K::Function {
                        self.function(depth, false)?;
                        self.close(first, start, A::ExportDefaultDeclaration);
                        continue;
                    }
                    self.expr(depth)?;
                    A::ExportDefaultDeclaration
                }
                K::Ident | K::Module | K::This if !export => {
                    self.expr(depth)?;
                    A::ExpressionStatement
                }
                _ => return None,
            };
            if self.token.kind() == K::Semicolon {
                self.bump()?;
            } else if !matches!(self.token.kind(), K::Eof | K::RCurly)
                && !self.token.is_on_new_line()
            {
                return None;
            }
            if export && kind == A::VariableDeclaration {
                self.close(first, decl_start, kind);
                self.close(first, start, A::ExportDeclaration);
            } else {
                self.close(first, start, kind);
            }
        }
        Some(())
    }

    fn function(&mut self, depth: u32, name_required: bool) -> Option<()> {
        let first = self.mark()?;
        let start = self.token.start();
        self.bump()?;
        if name_required || self.token.kind() == K::Ident {
            self.binding()?;
        }
        let params = self.mark()?;
        let paren = self.token.start();
        self.expect(K::LParen)?;
        self.parameters(params, paren)?;
        self.body(depth + 1)?;
        self.close(first, start, A::Function);
        Some(())
    }

    fn parameters(&mut self, first: u32, start: u32) -> Option<()> {
        while self.token.kind() != K::RParen {
            let item = self.mark()?;
            let name = self.token.start();
            self.binding()?;
            self.close(item, name, A::FormalParameter);
            if self.token.kind() != K::Comma {
                break;
            }
            self.bump()?;
        }
        self.expect(K::RParen)?;
        self.close(first, start, A::FormalParameters);
        Some(())
    }

    fn body(&mut self, depth: u32) -> Option<()> {
        if depth >= 64 {
            return None;
        }
        let first = self.mark()?;
        let start = self.token.start();
        self.expect(K::LCurly)?;
        self.statements(false, depth)?;
        self.expect(K::RCurly)?;
        self.close(first, start, A::FunctionBody);
        Some(())
    }

    fn expr(&mut self, depth: u32) -> Option<()> {
        self.expression(depth, P::Assign as u8)
    }

    fn expression(&mut self, depth: u32, minimum: u8) -> Option<()> {
        if depth >= 64 {
            return None;
        }
        let first = self.mark()?;
        let start = self.token.start();
        let token = self.token.kind();
        if token.is_unary_operator() {
            self.bump()?;
            self.expression(depth + 1, P::Prefix as u8)?;
            self.emit(first, start, A::UnaryExpression, Operator::Unary(map_unary_operator(token)));
        } else {
            self.primary(first, start, depth)?;
        }

        if self.token.kind() == K::Arrow {
            if minimum != P::Assign as u8 || self.token.is_on_new_line() {
                return None;
            }
            match (token, self.nodes.last()?.kind) {
                (K::Ident, A::IdentifierReference) => {
                    self.nodes.last_mut()?.kind = A::BindingIdentifier;
                    self.close(first, start, A::FormalParameter);
                    self.close(first, start, A::FormalParameters);
                }
                (K::LParen, A::FormalParameters) => {}
                _ => return None,
            }
            self.bump()?;
            if self.token.kind() == K::LCurly {
                self.body(depth + 1)?;
            } else {
                self.expr(depth + 1)?;
            }
            self.close(first, start, A::ArrowFunctionExpression);
            return Some(());
        }

        loop {
            let token = self.token.kind();
            if token == K::Question && minimum <= P::Conditional as u8 {
                self.bump()?;
                self.expr(depth + 1)?;
                self.expect(K::Colon)?;
                self.expr(depth + 1)?;
                self.close(first, start, A::ConditionalExpression);
                return Some(());
            }
            if token.is_assignment_operator() && minimum <= P::Assign as u8 {
                if !matches!(
                    self.nodes.last()?.kind,
                    A::IdentifierReference
                        | A::StaticMemberExpression
                        | A::ComputedMemberExpression
                ) {
                    return None;
                }
                self.bump()?;
                self.expr(depth + 1)?;
                self.emit(
                    first,
                    start,
                    A::AssignmentExpression,
                    Operator::Assignment(map_assignment_operator(token)),
                );
                return Some(());
            }
            let Some(precedence) = kind_to_precedence(token) else { return Some(()) };
            if (precedence as u8) < minimum {
                return Some(());
            }
            // Angle brackets can introduce type arguments. Leave those and
            // TS assertions to the full parser, including their diagnostics.
            if matches!(token, K::As | K::Satisfies)
                || (self.typescript && matches!(token, K::LAngle | K::ShiftLeft))
                || (token == K::Star2 && self.nodes.last()?.kind == A::UnaryExpression)
            {
                return None;
            }
            let left = self.nodes.last()?.operator;
            self.bump()?;
            let right_min = precedence as u8 + u8::from(!precedence.is_right_associative());
            self.expression(depth + 1, right_min)?;
            if token.is_logical_operator() {
                let op = map_logical_operator(token);
                // Mixing ?? with && or || requires explicit parentheses.
                for side in [left, self.nodes.last()?.operator] {
                    if let Operator::Logical(child) = side
                        && (child == LogicalOperator::Coalesce) != (op == LogicalOperator::Coalesce)
                    {
                        return None;
                    }
                }
                self.emit(first, start, A::LogicalExpression, Operator::Logical(op));
            } else if token.is_binary_operator() {
                self.emit(
                    first,
                    start,
                    A::BinaryExpression,
                    Operator::Binary(map_binary_operator(token)),
                );
            } else {
                return None;
            }
        }
    }

    fn primary(&mut self, first: u32, start: u32, depth: u32) -> Option<()> {
        match self.token.kind() {
            K::Ident | K::Module => self.leaf(A::IdentifierReference)?,
            K::This => self.leaf(A::ThisExpression)?,
            // In primary position a slash starts a pattern. In the infix
            // loop the same tokens still mean division or divide-assignment.
            kind @ (K::Slash | K::SlashEq) => {
                self.token = self.lexer.next_regex(kind).0;
                if !self.lexer.errors.is_empty() {
                    return None;
                }
                self.leaf(A::RegExpLiteral)?;
            }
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
            K::Function => self.function(depth, false)?,
            K::LParen => {
                self.bump()?;
                if self.token.kind() == K::RParen {
                    self.parameters(first, start)?;
                    return (self.token.kind() == K::Arrow).then_some(());
                }
                // Delay classifying a lone identifier until the closing
                // parenthesis or comma resolves the arrow ambiguity.
                let ident = self.token.kind() == K::Ident;
                let name = self.token.start();
                self.expr(depth + 1)?;
                let single = ident
                    && self.nodes.len() == first as usize + 1
                    && self.nodes.last()?.kind == A::IdentifierReference
                    && self.nodes.last()?.span.start == name;
                if single && self.token.kind() == K::Comma {
                    self.nodes.last_mut()?.kind = A::BindingIdentifier;
                    self.close(first, name, A::FormalParameter);
                    self.bump()?;
                    self.parameters(first, start)?;
                    return (self.token.kind() == K::Arrow).then_some(());
                }
                let end = self.end;
                self.expect(K::RParen)?;
                if single && self.token.kind() == K::Arrow {
                    self.nodes.last_mut()?.kind = A::BindingIdentifier;
                    self.close(first, name, A::FormalParameter);
                    self.nodes.last_mut()?.span.end = end;
                    self.close(first, start, A::FormalParameters);
                    return Some(());
                }
                self.close(first, start, A::ParenthesizedExpression);
            }
            _ => return None,
        }
        let mut chain = false;
        loop {
            let optional = self.token.kind() == K::QuestionDot;
            let kind = match self.token.kind() {
                K::Dot | K::QuestionDot => {
                    chain |= optional;
                    if let Some((span, _, next)) = self.lexer.property_and_suffix() {
                        self.end = span.end;
                        self.token = next;
                        self.close(self.mark()?, span.start, A::IdentifierName);
                        A::StaticMemberExpression
                    } else {
                        self.bump()?;
                        match self.token.kind() {
                            K::LBrack | K::LParen if optional => self.call_or_index(depth)?,
                            name if name.is_identifier_name() => {
                                self.leaf(A::IdentifierName)?;
                                A::StaticMemberExpression
                            }
                            _ => return None,
                        }
                    }
                }
                K::LParen | K::LBrack => self.call_or_index(depth)?,
                _ => break,
            };
            self.close(first, start, kind);
            self.nodes.last_mut()?.optional = optional;
        }
        if chain {
            self.close(first, start, A::ChainExpression);
        }
        Some(())
    }

    fn call_or_index(&mut self, depth: u32) -> Option<A> {
        if self.token.kind() == K::LParen {
            self.list(K::RParen, depth)?;
            Some(A::CallExpression)
        } else {
            self.expect(K::LBrack)?;
            self.expr(depth + 1)?;
            self.expect(K::RBrack)?;
            Some(A::ComputedMemberExpression)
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
