//! Recognizes the property-read helper used by newer build handlers.
//!
//! Handlers call a helper that reads `object[key]` and handles VM wrapper objects. When either
//! operand is register-dependent, executing the helper branches over its host type checks, so
//! the read is represented directly instead.

use oxc::ast::ast::{AssignmentExpression, AssignmentTarget, Expression, Function, Statement};
use oxc::ast_visit::{Visit, walk};
use oxc::semantic::SymbolId;

use crate::js::ast::Script;
use crate::vm::HashMap;

/// Functions that implement a two-parameter property read.
pub(crate) fn recognize<'a>(
    script: Script<'a>,
    functions: &HashMap<SymbolId, &'a Function<'a>>,
) -> Vec<SymbolId> {
    let mut found = Vec::new();
    for (&symbol, function) in functions {
        if is_property_reader(script, function) {
            found.push(symbol);
        }
    }
    found
}

fn is_property_reader(script: Script<'_>, function: &Function<'_>) -> bool {
    let Some(parameters) = crate::vm::extract::parameters(&function.params) else {
        return false;
    };
    let [object, key] = parameters.as_slice() else {
        return false;
    };
    let Some(body) = &function.body else {
        return false;
    };
    if body
        .statements
        .iter()
        .any(|statement| matches!(statement, Statement::FunctionDeclaration(_)))
    {
        return false;
    }
    let mut finder = Finder {
        script,
        object: object.symbol_id(),
        key: key.symbol_id(),
        found: false,
        returns: false,
    };
    finder.visit_function_body(body);
    finder.found && finder.returns
}

struct Finder<'a> {
    script: Script<'a>,
    object: SymbolId,
    key: SymbolId,
    found: bool,
    returns: bool,
}

impl<'a> Finder<'a> {
    fn matches(&self, expression: &Expression<'a>) -> bool {
        let Expression::ComputedMemberExpression(member) = expression else {
            return false;
        };
        let Expression::Identifier(object) = member.object.without_parentheses() else {
            return false;
        };
        let Expression::Identifier(key) = member.expression.without_parentheses() else {
            return false;
        };
        self.script.symbol(object) == Some(self.object) && self.script.symbol(key) == Some(self.key)
    }
}

impl<'a> Visit<'a> for Finder<'a> {
    fn visit_assignment_expression(&mut self, assignment: &AssignmentExpression<'a>) {
        if let AssignmentTarget::AssignmentTargetIdentifier(_) = &assignment.left
            && self.matches(&assignment.right)
        {
            self.found = true;
        }
        walk::walk_assignment_expression(self, assignment);
    }

    fn visit_return_statement(&mut self, statement: &oxc::ast::ast::ReturnStatement<'a>) {
        self.returns = true;
        walk::walk_return_statement(self, statement);
    }

    fn visit_function(&mut self, _function: &Function<'a>, _flags: oxc::semantic::ScopeFlags) {}
}
