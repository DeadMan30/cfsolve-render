//! Recognition of the binary operator dispatcher used by newer builds.
//!
//! Handlers decode operator instructions through a small wrapper that calls a switch mapping
//! operation codes to JavaScript operators. Evaluating the wrapper on symbolic operands branches
//! over every type test, so the mapping is evaluated directly instead.

use oxc::ast::ast::{Expression, Function, Statement};
use oxc::ast_visit::{Visit, walk};
use oxc::semantic::SymbolId;
use oxc::syntax::operator::{BinaryOperator, UnaryOperator};

use super::super::value::Value;
use super::semantics;
use crate::js::ast::Script;
use crate::vm::{HashMap, convert, extract};

/// Operation codes mapped to the JavaScript operators they implement.
#[derive(Clone)]
pub(crate) struct Operators {
    codes: HashMap<u8, BinaryOperator>,
}

impl Operators {
    /// Recognizes the operator dispatcher beside the VM class, using `functions`.
    pub(super) fn recognize<'a>(
        script: Script<'a>,
        functions: &HashMap<SymbolId, &'a Function<'a>>,
    ) -> Option<(SymbolId, Self)> {
        for (&symbol, function) in functions {
            if let Some(codes) = operation_codes(script, function) {
                return Some((symbol, Self { codes }));
            }
        }
        None
    }

    /// Finds the dispatcher function that calls the code map.
    pub(super) fn find<'a>(
        script: Script<'a>,
        functions: &HashMap<SymbolId, &'a Function<'a>>,
        map: SymbolId,
    ) -> Option<&'a Function<'a>> {
        let mut found = None;
        for function in functions.values() {
            if extract::parameter_count(&function.params) != 3 {
                continue;
            }
            let mut calls = Calls {
                script,
                target: map,
                found: false,
            };
            for statement in &function.body.as_ref()?.statements {
                calls.visit_statement(statement);
            }
            if !calls.found {
                continue;
            }
            let parameters = extract::parameters(&function.params)?;
            if has_discriminant_switch(script, function, parameters[0].symbol_id()) {
                if found.is_some() {
                    return None;
                }
                found = Some(*function);
            }
        }
        found
    }

    /// Finds helper functions that the dispatcher delegates subsets of operation codes to, such
    /// as a separate relational comparator.
    pub(super) fn delegates<'a>(
        &self,
        script: Script<'a>,
        functions: &HashMap<SymbolId, &'a Function<'a>>,
        dispatcher: &'a Function<'a>,
    ) -> Vec<(SymbolId, Self)> {
        let Some(body) = dispatcher.body.as_ref() else {
            return Vec::new();
        };
        let Some(switch) = body
            .statements
            .iter()
            .find_map(|statement| match statement {
                Statement::SwitchStatement(switch) => Some(switch),
                _ => None,
            })
        else {
            return Vec::new();
        };
        let Expression::Identifier(discriminant) = switch.discriminant.without_parentheses() else {
            return Vec::new();
        };
        let Some(opcode) = script.symbol(discriminant) else {
            return Vec::new();
        };
        let mut delegates: HashMap<SymbolId, HashMap<u8, BinaryOperator>> = HashMap::default();
        let mut pending = Vec::new();
        for case in &switch.cases {
            if let Some(test) = &case.test
                && let Expression::NumericLiteral(literal) = test.without_parentheses()
                && let Some(code) = convert::byte(literal.value)
            {
                pending.push(code);
            }
            if case.consequent.is_empty() {
                continue;
            }
            let codes = std::mem::take(&mut pending);
            let [Statement::ReturnStatement(statement)] = case.consequent.as_slice() else {
                continue;
            };
            let Some(argument) = &statement.argument else {
                continue;
            };
            let Expression::CallExpression(call) = argument.without_parentheses() else {
                continue;
            };
            let Expression::Identifier(callee) = call.callee.without_parentheses() else {
                continue;
            };
            let Some(symbol) = script.symbol(callee) else {
                continue;
            };
            let Some(&function) = functions.get(&symbol) else {
                continue;
            };
            if extract::parameter_count(&function.params) != 3 {
                continue;
            }
            let [first, _, _] = call.arguments.as_slice() else {
                continue;
            };
            let Some(first) = first.as_expression() else {
                continue;
            };
            let Expression::Identifier(name) = first.without_parentheses() else {
                continue;
            };
            if script.symbol(name) != Some(opcode) {
                continue;
            }
            for code in codes {
                if let Some(operator) = self.codes.get(&code).copied() {
                    delegates.entry(symbol).or_default().insert(code, operator);
                }
            }
        }
        delegates
            .into_iter()
            .map(|(symbol, codes)| (symbol, Self { codes }))
            .collect()
    }

    /// Applies the operator with a concrete operation code.
    pub(super) fn call<'ast>(&self, arguments: &[Value<'ast>]) -> Option<Value<'ast>> {
        let [Value::Number(code), left, right] = arguments else {
            return None;
        };
        let operator = *self.codes.get(&convert::byte(*code)?)?;
        if !left.contains_symbolic() && !right.contains_symbolic() {
            return None;
        }
        Some(semantics::binary_value(
            operator,
            left.clone(),
            right.clone(),
        ))
    }
}

/// Reads the switch that maps operation codes to binary operators.
fn operation_codes(
    script: Script<'_>,
    function: &Function<'_>,
) -> Option<HashMap<u8, BinaryOperator>> {
    if extract::parameter_count(&function.params) != 3 {
        return None;
    }
    let parameters = extract::parameters(&function.params)?;
    let body = function.body.as_ref()?;
    let switch = body
        .statements
        .iter()
        .find_map(|statement| match statement {
            Statement::SwitchStatement(switch) => Some(switch),
            Statement::EmptyStatement(_) => None,
            Statement::ReturnStatement(statement) if statement.argument.is_none() => None,
            _ => None,
        })?;
    if body.statements.iter().any(|statement| !match statement {
        Statement::SwitchStatement(_) | Statement::EmptyStatement(_) => true,
        Statement::ReturnStatement(statement) => statement.argument.is_none(),
        _ => false,
    }) {
        return None;
    }
    let discriminant = switch.discriminant.without_parentheses();
    let Expression::Identifier(discriminant) = discriminant else {
        return None;
    };
    if script.symbol(discriminant) != Some(parameters[0].symbol_id()) {
        return None;
    }
    let mut codes = HashMap::default();
    for case in &switch.cases {
        let Some(test) = &case.test else {
            continue;
        };
        let Expression::NumericLiteral(code) = test.without_parentheses() else {
            return None;
        };
        let [Statement::ReturnStatement(statement)] = case.consequent.as_slice() else {
            return None;
        };
        let Some(argument) = &statement.argument else {
            return None;
        };
        let Expression::BinaryExpression(binary) = argument.without_parentheses() else {
            return None;
        };
        let [Expression::Identifier(left), Expression::Identifier(right)] = [
            binary.left.without_parentheses(),
            binary.right.without_parentheses(),
        ] else {
            return None;
        };
        let left = script.symbol(left)?;
        let right = script.symbol(right)?;
        let operands = [parameters[1].symbol_id(), parameters[2].symbol_id()];
        if !((left == operands[0] && right == operands[1])
            || (left == operands[1] && right == operands[0]))
        {
            return None;
        }
        codes.insert(convert::byte(code.value)?, binary.operator);
    }
    (!codes.is_empty()).then_some(codes)
}

struct Calls<'a> {
    script: Script<'a>,
    target: SymbolId,
    found: bool,
}

impl<'a> Visit<'a> for Calls<'a> {
    fn visit_call_expression(&mut self, call: &oxc::ast::ast::CallExpression<'a>) {
        if let Expression::Identifier(callee) = call.callee.without_parentheses()
            && self.script.symbol(callee) == Some(self.target)
        {
            self.found = true;
        }
        if !self.found {
            walk::walk_call_expression(self, call);
        }
    }
}

fn has_discriminant_switch(
    script: Script<'_>,
    function: &Function<'_>,
    parameter: SymbolId,
) -> bool {
    let Some(body) = &function.body else {
        return false;
    };
    body.statements.iter().any(|statement| {
        let Statement::SwitchStatement(switch) = statement else {
            return false;
        };
        let Expression::Identifier(name) = switch.discriminant.without_parentheses() else {
            return false;
        };
        script.symbol(name) == Some(parameter)
    })
}

/// Unary operation codes mapped to the JavaScript operators they implement.
#[derive(Clone)]
pub(crate) struct UnaryOperators {
    codes: HashMap<u8, UnaryOperator>,
}

impl UnaryOperators {
    /// Recognizes a two-parameter unary operator helper in `functions`.
    pub(super) fn recognize<'a>(
        script: Script<'a>,
        functions: &HashMap<SymbolId, &'a Function<'a>>,
    ) -> Vec<(SymbolId, Self)> {
        let mut found = Vec::new();
        for (&symbol, function) in functions {
            if extract::parameter_count(&function.params) != 2 {
                continue;
            }
            let Some(parameters) = extract::parameters(&function.params) else {
                continue;
            };
            let Some(body) = &function.body else {
                continue;
            };
            let code = parameters[0].symbol_id();
            let mut visitor = UnaryFinder {
                script,
                code,
                codes: HashMap::default(),
            };
            for statement in &body.statements {
                visitor.visit_statement(statement);
            }
            if visitor.codes.len() >= 2 {
                found.push((
                    symbol,
                    Self {
                        codes: visitor.codes,
                    },
                ));
            }
        }
        found
    }

    pub(super) fn call<'ast>(&self, arguments: &[Value<'ast>]) -> Option<Value<'ast>> {
        let [Value::Number(code), operand] = arguments else {
            return None;
        };
        let operator = *self.codes.get(&convert::byte(*code)?)?;
        if !operand.contains_symbolic() {
            return None;
        }
        Some(semantics::unary_value(operator, operand.clone()))
    }
}

struct UnaryFinder<'a> {
    script: Script<'a>,
    code: SymbolId,
    codes: HashMap<u8, UnaryOperator>,
}

impl<'a> UnaryFinder<'a> {
    fn code_test(&self, expression: &Expression<'a>) -> Option<u8> {
        let Expression::BinaryExpression(binary) = expression.without_parentheses() else {
            return None;
        };
        if !matches!(
            binary.operator,
            BinaryOperator::StrictEquality | BinaryOperator::Equality
        ) {
            return None;
        }
        let number = |expression: &Expression<'a>| match expression.without_parentheses() {
            Expression::NumericLiteral(literal) => convert::byte(literal.value),
            _ => None,
        };
        let symbol = |expression: &Expression<'a>| match expression.without_parentheses() {
            Expression::Identifier(name) => self.script.symbol(name),
            _ => None,
        };
        number(&binary.left)
            .filter(|_| symbol(&binary.right) == Some(self.code))
            .or_else(|| number(&binary.right).filter(|_| symbol(&binary.left) == Some(self.code)))
    }

    fn unary_return(&self, statement: &Statement<'a>) -> Option<UnaryOperator> {
        match statement {
            Statement::ReturnStatement(statement) => {
                let argument = statement.argument.as_ref()?.without_parentheses();
                let Expression::UnaryExpression(unary) = argument else {
                    return None;
                };
                Some(unary.operator)
            }
            Statement::BlockStatement(block) => {
                let [statement] = block.body.as_slice() else {
                    return None;
                };
                self.unary_return(statement)
            }
            _ => None,
        }
    }
}

impl<'a> Visit<'a> for UnaryFinder<'a> {
    fn visit_if_statement(&mut self, branch: &oxc::ast::ast::IfStatement<'a>) {
        if let Some(code) = self.code_test(&branch.test)
            && let Some(operator) = self.unary_return(&branch.consequent)
        {
            self.codes.insert(code, operator);
        }
        walk::walk_if_statement(self, branch);
    }

    fn visit_switch_statement(&mut self, switch: &oxc::ast::ast::SwitchStatement<'a>) {
        let Expression::Identifier(discriminant) = switch.discriminant.without_parentheses() else {
            walk::walk_switch_statement(self, switch);
            return;
        };
        if self.script.symbol(discriminant) == Some(self.code) {
            for case in &switch.cases {
                let Some(test) = &case.test else {
                    continue;
                };
                let Expression::NumericLiteral(literal) = test.without_parentheses() else {
                    continue;
                };
                let Some(code) = convert::byte(literal.value) else {
                    continue;
                };
                let [statement] = case.consequent.as_slice() else {
                    continue;
                };
                if let Some(operator) = self.unary_return(statement) {
                    self.codes.insert(code, operator);
                }
            }
        }
        walk::walk_switch_statement(self, switch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::js::ast::ParsedScript;
    use crate::vm::Term;
    use crate::vm::extract::functions;

    #[test]
    fn recognizes_operator_table_and_dispatcher() {
        let source = "function map(op, a, b) { switch (op) { case 159: return a + b; case 23: return b === a; default: throw new TypeError(); } } function dispatch(op, a, b) { if (typeof a === 'number' && typeof b === 'number') return map(op, a, b); switch (op) { case 159: return a + b; default: throw new TypeError(); } }";
        let parsed = ParsedScript::parse("t", source).expect("source parses");
        let script = parsed.script();
        let functions = functions(&script.program.body);
        let (map, operators) = Operators::recognize(script, &functions).expect("operator table");
        assert_eq!(operators.codes.get(&159), Some(&BinaryOperator::Addition));
        assert_eq!(
            operators.codes.get(&23),
            Some(&BinaryOperator::StrictEquality)
        );
        let dispatcher = Operators::find(script, &functions, map).expect("dispatcher");
        assert_eq!(
            dispatcher.body.as_ref().map(|body| body.statements.len()),
            Some(2)
        );
        let left = Value::symbolic(Term::Reg(0));
        let right = Value::symbolic(Term::Reg(1));
        let result = operators.call(&[Value::Number(159.0), left.clone(), right.clone()]);
        assert_eq!(
            result.map(|value| value.expr()),
            Some(Term::Binary(
                BinaryOperator::Addition,
                Box::new(Term::Reg(0)),
                Box::new(Term::Reg(1)),
            ))
        );
        assert!(
            operators
                .call(&[Value::Number(159.0), Value::Number(1.0), Value::Number(2.0)])
                .is_none()
        );
    }
}
