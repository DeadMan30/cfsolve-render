//! VM state initialized from the script before any program runs: setup bindings, register
//! layout, instance fields, and opcode handlers. [`Session::constructed`] adds the constructor
//! fields that depend on a program.
//!
//! Each handler run copies mutable values; see [`super::interpret`]. Only lazily compiled plans
//! are cached between runs, besides the decrypted strings a loaded program caches.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use anyhow::{Context, Result, bail, ensure};
use oxc::ast::AstKind;
use oxc::ast::ast::{
    AssignmentExpression, AssignmentTarget, BindingPattern, CallExpression, Expression, Function,
    MemberExpression, ObjectExpression, Statement,
};
use oxc::semantic::SymbolId;
use oxc::syntax::operator::BinaryOperator;

use super::extract::{self, Accessors, Handler, RunFunction};
use super::interpret::{self, Branching, Frozen, Intrinsics, Plans, Run, Spare, StringDecoder};
use super::machine::Definition;
use super::output::{Constant, Position, Term};
use super::registers::{Member, Names};
use super::value::Value;
use super::{HashMap, convert};
use crate::js::ast::{self, Binding, Script};

pub(crate) struct Session<'ast> {
    /// The script defining the VM, which resolves its bindings.
    pub script: Script<'ast>,
    /// Functions declared beside the class: handlers and their helpers.
    pub functions: HashMap<SymbolId, &'ast Function<'ast>>,
    /// Function values created lazily and shared across runs. Functions declared beside the
    /// class capture no state that a run can change.
    pub function_values: RefCell<HashMap<SymbolId, Value<'ast>>>,
    /// Lazily prepared handlers and helpers, including unsupported functions.
    pub compiled: Plans<'ast>,
    pub spare: RefCell<Spare<'ast>>,
    /// Session binding objects handler runs share instead of copying.
    pub frozen: Frozen,
    /// What exploration has learned about each handler's paths, by handler address.
    pub branching: RefCell<HashMap<usize, Branching>>,
    pub bindings: HashMap<Binding<'ast>, Value<'ast>>,
    /// Bindings interrupted setup statements may have written, with their errors. Reading them
    /// stops interpretation.
    pub unavailable: HashMap<Binding<'ast>, String>,
    pub layout: Layout,
    /// Handler state: registers, register mask, and state-register indices.
    pub state: HashMap<String, Value<'ast>>,
    /// Initial register stacks created by the constructor for handler execution.
    pub initial: Vec<(u8, Value<'ast>)>,
    /// Function used to decrypt string records stored in registers.
    pub record_decoder: Option<&'ast Function<'ast>>,
    /// The register file's reader and writer, which the run function calls.
    pub accessors: Option<Accessors<'ast>>,
    /// Script functions run natively.
    pub intrinsics: Intrinsics,
    /// The record decoder, run natively, if it has the recognized shape.
    pub string_decoder: Option<StringDecoder<'ast>>,
    /// The symbol the instance keeps its program under, if any.
    pub program_key: Option<Rc<()>>,
    /// Instance objects stored under the remaining symbols.
    pub symbol_fields: Vec<(Rc<()>, Value<'ast>)>,
    /// Other fields the constructor initializes, including the string-hash cache that hashed
    /// comparisons use.
    pub fields: HashMap<String, Value<'ast>>,
    /// The constructor's statements.
    constructor: &'ast [Statement<'ast>],
    /// The constructor's parameter symbols, in order.
    constructor_parameters: Vec<SymbolId>,
    /// Values bound to the constructor's parameters.
    constructor_arguments: Vec<Value<'ast>>,
    pub handlers: HashMap<u8, Handler<'ast>>,
    /// The register-file field names used by this build.
    pub members: Names,
    /// Where the program runner starts a program.
    pub entry: Position,
}

/// Instance state register indices, with zero as the per-run register mask.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Layout {
    pub pc: u8,
    pub key: u8,
    pub program: u8,
    pub cells: u8,
}

impl<'ast> Session<'ast> {
    /// Evaluates the setup before and beside the VM class `definition` finds, then the
    /// constructor.
    pub(super) fn try_new(definition: &Definition<'ast>) -> Result<Self> {
        let &Definition {
            script,
            body,
            class,
            ref prelude,
            ref functions,
            ref outer,
            ref run,
            entry,
            ..
        } = definition;
        let constructor = extract::constructor(class)?;
        let constructor_parameters = extract::constructor_parameters(class)?;
        let handlers = extract::handlers(script, functions, &run.dispatch)?;
        let record_decoder = extract::record_decoder(script, run.accessors.read)
            .and_then(|symbol| functions.get(&symbol).copied());
        let members = Names::detect(run.accessors.read, run.accessors.write);
        let mut session = Self {
            functions: functions.clone(),
            handlers,
            members,
            entry,
            record_decoder,
            accessors: Some(run.accessors),
            ..Self::unevaluated(script, constructor)
        };
        let interpret::Setup {
            bindings,
            unavailable,
            outer: outer_values,
        } = interpret::setup(&session, prelude, outer, &body.statements);
        session.bindings = bindings;
        session.unavailable = unavailable;
        let first = outer_values
            .first()
            .map(|(_, value)| value.clone())
            .unwrap_or(Value::Undefined);
        let second = outer_values
            .get(1)
            .map(|(_, value)| value.clone())
            .unwrap_or(Value::Undefined);
        session.constructor_parameters = constructor_parameters;
        session.constructor_arguments = vec![
            Value::Undefined,
            Value::Namespace(Rc::default()),
            first,
            second,
        ];
        let constructed = construct(
            &mut Run::method(&session),
            constructor,
            &session.constructor_parameters,
            &session.constructor_arguments,
            functions,
        );
        recover_state(&mut session, run, &constructed)?;
        session.symbol_fields = constructed.objects;
        session.program_key = match &constructed.programs[..] {
            [] => None,
            [symbol] => Some(symbol.clone()),
            symbols => bail!("the VM constructor keys {} values by symbol", symbols.len()),
        };
        session.fields = concrete(constructed.fields);
        session.intrinsics = interpret::intrinsics(&session);
        session.string_decoder = StringDecoder::recognize(&session);
        session.frozen = Frozen::of(&session.bindings);
        Ok(session)
    }

    fn unevaluated(script: Script<'ast>, constructor: &'ast [Statement<'ast>]) -> Self {
        Self {
            script,
            functions: HashMap::default(),
            function_values: RefCell::default(),
            compiled: Plans::default(),
            spare: RefCell::default(),
            frozen: Frozen::default(),
            branching: RefCell::default(),
            bindings: HashMap::default(),
            unavailable: HashMap::default(),
            layout: Layout::default(),
            state: HashMap::default(),
            program_key: None,
            symbol_fields: Vec::new(),
            initial: Vec::new(),
            record_decoder: None,
            accessors: None,
            intrinsics: Intrinsics::default(),
            string_decoder: None,
            fields: HashMap::default(),
            constructor,
            constructor_parameters: Vec::new(),
            constructor_arguments: Vec::new(),
            handlers: HashMap::default(),
            members: Names::Legacy,
            entry: Position::new(0, 0),
        }
    }

    /// Evaluates the constructor fields for `program`, including program-dependent data such as
    /// its string table.
    pub(super) fn constructed(&self, program: &[u8]) -> HashMap<String, Value<'ast>> {
        concrete(
            construct(
                &mut Run::constructor(self, program),
                self.constructor,
                &self.constructor_parameters,
                &self.constructor_arguments,
                &self.functions,
            )
            .fields,
        )
    }

    /// The function declared beside the class that `binding` refers to.
    pub(crate) fn function(&self, binding: Binding<'ast>) -> Option<&'ast Function<'ast>> {
        match binding {
            Binding::Symbol(symbol) => self.functions.get(&symbol).copied(),
            Binding::Global(_) => None,
        }
    }
}

#[cfg(test)]
impl<'ast> Session<'ast> {
    /// Creates an empty session over `script` for interpreter tests. Declares the script's
    /// function declarations beside the class.
    pub(crate) fn empty(script: Script<'ast>) -> Self {
        Self {
            functions: extract::functions(&script.program.body),
            ..Self::unevaluated(script, &[])
        }
    }

    /// The function the script declares as `name`.
    pub(crate) fn declared(&self, name: &str) -> &'ast Function<'ast> {
        let symbol = self.script.scoping.get_root_binding(name.into());
        self.functions[&symbol.expect("the function is declared")]
    }
}

/// Values initialized by the constructor.
#[derive(Default)]
struct Constructed<'a> {
    fields: HashMap<String, Value<'a>>,
    /// Symbol-keyed values other than object literals, including the program.
    programs: Vec<Rc<()>>,
    /// Object literals indexed by their symbol keys.
    objects: Vec<(Rc<()>, Value<'a>)>,
    /// Source fields for the register file program counter and dispatch key indices.
    pc: Option<String>,
    key: Option<String>,
    registers: Vec<RegisterWrite<'a>>,
}

/// Matches register writes as `<file>.write(<mask> ^ <register>, <value>)` or equivalent helper
/// calls: `store(<file>, <mask> ^ <register>, <value>)`.
struct RegisterWrite<'a> {
    /// The field holding the register file.
    file: String,
    /// The field holding the index mask.
    mask: String,
    register: u8,
    value: Value<'a>,
}

/// Locals holding copies of instance fields, by binding.
type Copies<'a> = HashMap<Binding<'a>, String>;

/// Evaluates object literal properties. Uses null for properties computed from program bytes, such
/// as the word array used by a faster string decoder. This makes handlers use byte-by-byte decoding
/// instead.
fn object_fields<'a>(run: &mut Run<'a, '_>, object: &'a ObjectExpression<'a>) -> Value<'a> {
    let properties = ast::key_values(object)
        .filter_map(|property| {
            let name = ast::key_str(&property.key, property.computed)?.to_owned();
            let value = run
                .expression(&property.value)
                .ok()
                .filter(|value| !value.is_symbolic());
            Some((name, value.unwrap_or(Value::Null)))
        })
        .collect();
    Value::Object(Rc::new(RefCell::new(properties)))
}

/// Evaluates constructor field assignments in order through `run`, including nested blocks. Follows
/// field copies through locals to find the source fields for the program counter and dispatch key
/// indices.
fn construct<'a>(
    run: &mut Run<'a, '_>,
    constructor: &'a [Statement<'a>],
    parameters: &[SymbolId],
    arguments: &[Value<'a>],
    functions: &HashMap<SymbolId, &'a Function<'a>>,
) -> Constructed<'a> {
    for (parameter, argument) in parameters.iter().zip(arguments) {
        run.declare(Binding::Symbol(*parameter), argument.clone());
    }
    let mut constructed = Constructed::default();
    let mut copies = HashMap::default();
    construct_statements(run, constructor, &mut constructed, &mut copies, functions);
    constructed
}

fn construct_statements<'a>(
    run: &mut Run<'a, '_>,
    statements: impl IntoIterator<Item = &'a Statement<'a>>,
    constructed: &mut Constructed<'a>,
    copies: &mut Copies<'a>,
    functions: &HashMap<SymbolId, &'a Function<'a>>,
) {
    for statement in statements {
        match statement {
            Statement::BlockStatement(block) => {
                construct_statements(run, &block.body, constructed, copies, functions);
            }
            Statement::WhileStatement(looping) => {
                let script = run.source();
                let _ = script;
                if let Some(statements) = ast::flattened_switch(&looping.body) {
                    construct_statements(run, statements, constructed, copies, functions);
                }
            }
            Statement::ExpressionStatement(statement) => {
                construct_expression(run, &statement.expression, constructed, copies, functions);
            }
            // In `var copy = (local = this.field, this.other)`, `copy` receives the final operand,
            // `this.other`.
            Statement::VariableDeclaration(declaration) if !declaration.kind.is_using() => {
                for declarator in &declaration.declarations {
                    let Some(init) = &declarator.init else {
                        continue;
                    };
                    construct_expression(run, init, constructed, copies, functions);
                    let BindingPattern::BindingIdentifier(name) = &declarator.id else {
                        continue;
                    };
                    let value = match init.without_parentheses() {
                        Expression::SequenceExpression(sequence)
                            if let Some(last) = sequence.expressions.last() =>
                        {
                            last.without_parentheses()
                        }
                        value => value,
                    };
                    track_copy(
                        run.source(),
                        Binding::Symbol(name.symbol_id()),
                        value,
                        copies,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Visits assignments in `expr` in evaluation order, including sequence operands.
fn construct_expression<'a>(
    run: &mut Run<'a, '_>,
    expr: &'a Expression<'a>,
    constructed: &mut Constructed<'a>,
    copies: &mut Copies<'a>,
    functions: &HashMap<SymbolId, &'a Function<'a>>,
) {
    match expr {
        Expression::ParenthesizedExpression(paren) => {
            construct_expression(run, &paren.expression, constructed, copies, functions);
        }
        Expression::SequenceExpression(sequence) => {
            for expr in &sequence.expressions {
                construct_expression(run, expr, constructed, copies, functions);
            }
        }
        Expression::AssignmentExpression(assign) => {
            construct_assignment(run, assign, constructed, copies);
        }
        Expression::CallExpression(call) => {
            let script = run.source();
            let mut stored = false;
            let write = match (ast::method_call(expr, "write"), &call.arguments[..]) {
                (Some((file, _)), [index, value]) => Some((
                    file,
                    ast::argument_expression(index),
                    ast::argument_expression(value),
                )),
                (None, [file, index, value]) => Some((
                    ast::argument_expression(file),
                    ast::argument_expression(index),
                    ast::argument_expression(value),
                )),
                _ => None,
            };
            if let Some((file, index, value)) = write
                && let Expression::Identifier(file) = file
                && let Some(file) = copies.get(&script.binding(file))
                && let Some((mask, register)) = masked_index(script, index, copies)
                && let Ok(value) = run.expression(value)
            {
                constructed.registers.push(RegisterWrite {
                    file: file.clone(),
                    mask,
                    register,
                    value,
                });
                stored = true;
            }
            if !stored {
                construct_helper_call(run, call, constructed, copies, functions);
            }
        }
        _ => {}
    }
}

/// Recognises constructor calls to helper functions declared beside the VM class that directly
/// assign the register index fields or write an empty array to a register.
fn construct_helper_call<'a>(
    run: &mut Run<'a, '_>,
    call: &'a oxc::ast::ast::CallExpression<'a>,
    constructed: &mut Constructed<'a>,
    copies: &mut Copies<'a>,
    functions: &HashMap<SymbolId, &'a Function<'a>>,
) {
    let script = run.source();
    let Expression::Identifier(callee) = &call.callee else {
        return;
    };
    let Some(symbol) = script.symbol(callee) else {
        return;
    };
    let Some(function) = functions.get(&symbol).copied() else {
        return;
    };
    if empty_array_register_helper(script, function)
        && let Some(file) = call
            .arguments
            .first()
            .and_then(|argument| argument.as_expression())
            .and_then(|argument| copied_field(script, argument, copies))
        && let Some(index) = call
            .arguments
            .get(1)
            .and_then(|argument| argument.as_expression())
        && let Some((mask, register)) = masked_index(script, index, copies)
    {
        constructed.registers.push(RegisterWrite {
            file,
            mask,
            register,
            value: Value::array(Vec::new()),
        });
        return;
    }
    let Some((pc, key)) = register_index_parameters(script, function, run.members()) else {
        return;
    };
    if let Some(argument) = call
        .arguments
        .get(pc)
        .and_then(|argument| argument.as_expression())
        && let Some(field) = copied_field(script, argument, copies)
    {
        constructed.pc = Some(field);
    }
    if let Some(argument) = call
        .arguments
        .get(key)
        .and_then(|argument| argument.as_expression())
        && let Some(field) = copied_field(script, argument, copies)
    {
        constructed.key = Some(field);
    }
}

/// Whether `function` stores an empty array in the register index passed as its second parameter,
/// as the constructor helper that seeds the initial stacks does.
fn empty_array_register_helper<'a>(script: Script<'a>, function: &'a Function<'a>) -> bool {
    use std::collections::HashSet;

    use oxc::syntax::operator::AssignmentOperator;

    struct Finder<'s, 'a> {
        script: Script<'a>,
        registers: SymbolId,
        index: SymbolId,
        empty: HashSet<SymbolId>,
        found: bool,
        _marker: std::marker::PhantomData<&'s ()>,
    }

    impl<'a> oxc::ast_visit::Visit<'a> for Finder<'_, 'a> {
        fn visit_assignment_expression(&mut self, assignment: &AssignmentExpression<'a>) {
            if assignment.operator == AssignmentOperator::Assign
                && let AssignmentTarget::AssignmentTargetIdentifier(name) = &assignment.left
                && matches!(&assignment.right, Expression::ArrayExpression(array) if array.elements.is_empty())
                && let Some(symbol) = self.script.symbol(name)
            {
                self.empty.insert(symbol);
            }
            oxc::ast_visit::walk::walk_assignment_expression(self, assignment);
        }

        fn visit_call_expression(&mut self, call: &CallExpression<'a>) {
            if call.arguments.len() >= 3
                && let Some(first) = call
                    .arguments
                    .first()
                    .and_then(|argument| argument.as_expression())
                && let Some(second) = call
                    .arguments
                    .get(1)
                    .and_then(|argument| argument.as_expression())
                && let Some(third) = call
                    .arguments
                    .get(2)
                    .and_then(|argument| argument.as_expression())
                && self.script.refers_to(first, self.registers)
                && self.script.refers_to(second, self.index)
                && let Expression::Identifier(name) = third
                && self
                    .script
                    .symbol(name)
                    .is_some_and(|symbol| self.empty.contains(&symbol))
            {
                self.found = true;
            }
            oxc::ast_visit::walk::walk_call_expression(self, call);
        }
    }

    let Some(registers) = extract::parameter(&function.params, 0).map(|name| name.symbol_id())
    else {
        return false;
    };
    let Some(index) = extract::parameter(&function.params, 1).map(|name| name.symbol_id()) else {
        return false;
    };
    let Some(body) = function.body.as_deref() else {
        return false;
    };
    let mut finder = Finder {
        script,
        registers,
        index,
        empty: HashSet::new(),
        found: false,
        _marker: std::marker::PhantomData,
    };
    oxc::ast_visit::Visit::visit_function_body(&mut finder, body);
    finder.found
}

/// Finds the parameters a helper assigns to the register file's program counter and dispatch key
/// index fields.
fn register_index_parameters<'a>(
    script: Script<'a>,
    function: &'a Function<'a>,
    names: Names,
) -> Option<(usize, usize)> {
    let body = function.body.as_deref()?;
    let object = extract::parameter(&function.params, 0)?.symbol_id();
    let parameters: Vec<SymbolId> = (0..function.params.items.len())
        .map(|index| extract::parameter(&function.params, index).map(|name| name.symbol_id()))
        .collect::<Option<_>>()?;
    let mut pc = None;
    let mut key = None;
    for node in script.nodes.iter() {
        let AstKind::AssignmentExpression(assignment) = node.kind() else {
            continue;
        };
        if !body.span.contains_inclusive(assignment.span) {
            continue;
        }
        let Some(target) = assignment.left.as_member_expression() else {
            continue;
        };
        if !script.refers_to(target.object(), object) {
            continue;
        }
        let Some(member) = ast::member_str(target).and_then(|name| names.member(name)) else {
            continue;
        };
        let Expression::Identifier(value) = &assignment.right else {
            continue;
        };
        let Some(position) = script
            .symbol(value)
            .and_then(|symbol| parameters.iter().position(|&parameter| parameter == symbol))
        else {
            continue;
        };
        match member {
            Member::PcIndex => pc = Some(position),
            Member::KeyIndex => key = Some(position),
            _ => {}
        }
    }
    Some((pc?, key?))
}

/// Extracts the mask field and register from `<mask> ^ <register>`. The mask can be a field access
/// or a local copy of one.
fn masked_index<'a>(
    script: Script<'a>,
    index: &Expression<'a>,
    copies: &Copies<'a>,
) -> Option<(String, u8)> {
    let Expression::BinaryExpression(xor) = index.without_parentheses() else {
        return None;
    };
    if xor.operator != BinaryOperator::BitwiseXOR {
        return None;
    }
    let field = |expr: &Expression<'a>| copied_field(script, expr.without_parentheses(), copies);
    let register = |expr: &Expression<'a>| convert::byte(ast::number(expr)?);
    match (field(&xor.left), field(&xor.right)) {
        (Some(mask), None) => Some((mask, register(&xor.right)?)),
        (None, Some(mask)) => Some((mask, register(&xor.left)?)),
        _ => None,
    }
}

fn construct_assignment<'a>(
    run: &mut Run<'a, '_>,
    assign: &'a AssignmentExpression<'a>,
    constructed: &mut Constructed<'a>,
    copies: &mut Copies<'a>,
) {
    let script = run.source();
    if let AssignmentTarget::AssignmentTargetIdentifier(name) = &assign.left {
        let binding = script.binding(name);
        track_copy(script, binding, &assign.right, copies);
        if let Ok(value) = run.expression(&assign.right) {
            run.declare(binding, value);
        }
        return;
    }
    let Some(target) = assign.left.as_member_expression() else {
        return;
    };
    match target.object() {
        Expression::ThisExpression(_) => {
            if let Some(field) = ast::member_str(target).map(str::to_owned) {
                let value = run.expression(&assign.right);
                let written: Vec<(String, Value<'a>)> = run
                    .written_fields()
                    .iter()
                    .map(|(name, value)| (name.clone(), value.clone()))
                    .collect();
                constructed.fields.extend(written);
                if let Ok(value) = value {
                    constructed.fields.insert(field, value);
                }
            } else if let MemberExpression::ComputedMemberExpression(target) = target
                && let Ok(Value::Symbol(symbol)) = run.expression(&target.expression)
            {
                match &assign.right {
                    Expression::ObjectExpression(object) => {
                        let value = object_fields(run, object);
                        constructed.objects.push((symbol, value));
                    }
                    _ => constructed.programs.push(symbol),
                }
            }
        }
        Expression::Super(_) => {}
        // `registers.<index> = <copy of a field>`.
        _ => {
            let field = copied_field(script, &assign.right, copies);
            match ast::member_str(target).and_then(|name| run.members().member(name)) {
                Some(Member::PcIndex) => constructed.pc = field,
                Some(Member::KeyIndex) => constructed.key = field,
                _ => {}
            }
        }
    }
}

/// Records the source field if assigning `value` makes local `binding` a copy of that field.
fn track_copy<'a>(
    script: Script<'a>,
    binding: Binding<'a>,
    value: &Expression<'a>,
    copies: &mut Copies<'a>,
) {
    match copied_field(script, value, copies) {
        Some(field) => copies.insert(binding, field),
        None => copies.remove(&binding),
    };
}

/// Resolves the field read by `expr`, either directly as `this.field` or through a local copy.
fn copied_field<'a>(
    script: Script<'a>,
    expr: &Expression<'a>,
    copies: &Copies<'a>,
) -> Option<String> {
    match expr {
        Expression::Identifier(name) => copies.get(&script.binding(name)).cloned(),
        expr => extract::this_field(expr).map(str::to_owned),
    }
}

/// Keeps the fields whose values depend only on the script.
fn concrete<'a>(mut fields: HashMap<String, Value<'a>>) -> HashMap<String, Value<'a>> {
    fields.retain(|_, value| !value.is_symbolic());
    fields
}

/// Recovers the session's handler state, register layout, and initial register stacks. The
/// constructor computes indices as `this.<mask> ^ <register>` with a random mask per run. Uses
/// zero for the mask during analysis.
fn recover_state<'a>(
    session: &mut Session<'a>,
    names: &RunFunction<'_>,
    constructed: &Constructed<'a>,
) -> Result<()> {
    let fields = &constructed.fields;
    let pc = constructed
        .pc
        .as_deref()
        .context("the VM constructor sets no program counter register")?;
    let key = constructed
        .key
        .as_deref()
        .context("the VM constructor sets no dispatch key register")?;
    let mut state = HashMap::default();
    let mut masks = BTreeSet::new();
    let mut register = |name: &str| -> Result<u8> {
        let value = fields
            .get(name)
            .with_context(|| format!("the VM constructor sets no this.{name}"))?;
        let (mask, register) = masked(value)
            .with_context(|| format!("the VM constructor's this.{name} is not a register"))?;
        masks.extend(mask);
        state.insert(name.to_owned(), Value::Number(f64::from(register)));
        Ok(register)
    };
    let layout = Layout {
        pc: register(pc)?,
        key: register(key)?,
        program: register(&names.program)?,
        cells: register(&names.cells)?,
    };
    ensure!(
        masks.len() <= 1,
        "the VM's registers use {} masks",
        masks.len()
    );
    state.insert(names.registers.clone(), Value::Registers);
    let mask = masks.pop_first();
    // Collect constructor-created stacks, excluding the state registers used to start handlers.
    // Keep external objects, such as the global object, dependent on their registers so listing
    // readers can recognize how the program accesses them.
    let state_registers = [layout.pc, layout.key, layout.program, layout.cells];
    session.initial = constructed
        .registers
        .iter()
        .filter(|write| {
            write.file == names.registers
                && Some(&write.mask) == mask.as_ref()
                && !state_registers.contains(&write.register)
                && matches!(write.value, Value::Array(_))
        })
        .map(|write| (write.register, write.value.clone()))
        .collect();
    state.extend(mask.map(|mask| (mask, Value::Number(0.0))));
    session.state = state;
    session.layout = layout;
    Ok(())
}

/// Extracts the register and optional mask field from `this.<mask> ^ <register>` or a bare
/// `<register>`.
fn masked(value: &Value<'_>) -> Option<(Option<String>, u8)> {
    let term = match value {
        Value::Number(register) => return Some((None, convert::byte(*register)?)),
        Value::Symbolic(term) => &**term,
        _ => return None,
    };
    let Term::Binary(BinaryOperator::BitwiseXOR, left, right) = term else {
        return None;
    };
    match (&**left, &**right) {
        (Term::Field(mask), Term::Const(Constant::Number(register)))
        | (Term::Const(Constant::Number(register)), Term::Field(mask)) => {
            Some((Some(mask.clone()), convert::byte(*register)?))
        }
        _ => None,
    }
}
