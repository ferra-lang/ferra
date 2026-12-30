// Ferra borrow checker — Phase 4.
//
// Runs after the type checker and before codegen, on the AST, using the
// type checker's `ProgramInfo` (function signatures, struct/enum
// definitions, and the resolved type of every variable declaration) so it
// never re-derives types from scratch. It only needs Copy-vs-Move
// classification (`typecheck::is_copy`) plus a shallow `expr_ty` helper
// for the Copy-ness of composite values (tuples, fields, derefs, calls);
// the type checker has already validated every type.
//
// Model (SPEC §5, simplified v1):
// - One owner; assignment, argument passing and returning MOVE a value,
//   except `Copy` types (integers, floats, bool, char, `&T`, and tuples/
//   arrays of `Copy` types). `&mut T` is NOT `Copy`.
// - A borrow is live from its creation until the last use of the variable
//   holding it (non-lexical-style liveness, computed by a use-analysis
//   pass over each function before the checking pass). A borrow whose
//   holder is never used ends immediately after its creation statement.
// - `&T`: many may coexist. `&mut T`: exactly one, exclusive.
// - A borrow must not outlive its owner: returning or storing a reference
//   to a local is an error; returning a reference to a parameter is
//   allowed (simple elision rule, SPEC §5.5).
// - Moving out of borrowed content (`*r`, `a[i]`) is an error. Moving a
//   field out of an owned struct is approximated as moving the whole
//   struct (conservative: Rust allows the partial move).
// - Deref assignment (`*y = 1`, `*y += 1`) through a `&mut` is allowed
//   and does not move the referent. Moving a `Copy` value out of a deref
//   is allowed.
// - v1.1: moves are flow-sensitive across `if`/`match` branches: each
//   branch starts from the moved-state before the branch, so a move in
//   one branch does not poison a use in the other branch; after the
//   merge a value moved in any branch counts as moved (maybe-moved),
//   like Rust.
//
// Approximations / deliberate limitations (v1):
// - Liveness is computed at *statement* granularity: a use inside an
//   `if`/`match` branch is attributed to the enclosing statement, except
//   that uses inside a loop body are treated as live until the end of the
//   loop (a use in one iteration may run after a later statement in the
//   same body, on the next iteration). Verified against rustc: a borrow
//   used in one `if` branch does not block a conflicting borrow in the
//   other branch, but a borrow used in a loop body does block one created
//   later in the same body.
// - Places are tracked as (root variable, path of field/index/deref
//   steps). Two borrows conflict when their paths overlap (one is a
//   prefix of the other). Array indices are not distinguished: `&a[0]`
//   and `&mut a[1]` conservatively conflict; different struct fields do
//   not (`&p.x` vs `&mut p.y` is allowed).
// - Reborrowing through a `&mut` freezes the original reference (it
//   cannot be moved/copied while the reborrow is live); reborrowing
//   through a shared `&T` does not (verified against rustc).
// - A reference returned by a call is assumed to borrow from the call's
//   reference-typed arguments (their origins are unioned). A call
//   returning a reference with no reference-typed argument is assumed to
//   borrow a constant.
// - Storing a reference through a deref (`*r = &x;`) into a slot whose
//   owner cannot be determined is not lifetime-checked (documented gap).
// - Borrowing a `const` (`&N`) is rejected as a borrow of a temporary;
//   only literals get constant promotion (`&5` is allowed).
// - No definite-assignment analysis: `let x: T;` then using `x` before
//   any assignment is allowed (codegen zero-initialises it).
// - Error locations carry an accurate line but column 1: the Phase 1 AST
//   stores no per-expression columns, only per-statement lines.

use crate::ast::*;
use crate::typecheck::{contains_ref, is_copy, strip_refs, FnSigInfo, ProgramInfo, Ty};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// A borrow error with the line it was found on (column is 1: see the
/// header note — the Phase 1 AST stores no per-expression columns).
#[derive(Debug, Clone, PartialEq)]
pub struct BorrowError {
    pub message: String,
    pub line: usize,
    pub col: usize,
    /// File the error belongs to, when known (LSP §6.5). The
    /// checker sets this from the item→file map for the function
    /// being checked; `None` means "not yet attributed".
    pub file: Option<std::path::PathBuf>,
}

impl BorrowError {
    pub fn new(message: impl Into<String>, line: usize) -> Self {
        BorrowError {
            message: message.into(),
            line,
            col: 1,
            file: None,
        }
    }

}

impl fmt::Display for BorrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "error: {} at {}:{}", self.message, self.line, self.col)
    }
}
impl std::error::Error for BorrowError {}

/// Run the borrow checker on a program that already passed the type
/// checker. Returns the first borrow error found.
pub fn check(prog: &Program, info: &ProgramInfo) -> Result<(), BorrowError> {
    let mut ck = BChecker::new(prog, info);
    match ck.check_program() {
        Ok(()) => Ok(()),
        Err(mut e) => {
            // Attribute the error to the file of the function
            // being checked, when it carries no file (§6.5).
            if e.file.is_none() {
                e.file = ck.cur_file.clone();
            }
            Err(e)
        }
    }
}

type VarId = u32;

/// One step in a place path: a struct/tuple field, an array index, or a
/// dereference. A place is a root variable plus a path; two places
/// conflict when one path is a prefix of the other.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PathElem {
    Field(String),
    Index,
    Deref,
}

/// Where a reference value may point. Used to decide whether a reference
/// may escape its owner's scope (dangling return / borrow outliving its
/// owner) and to resolve places through derefs.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Origin {
    /// A borrow of the place (root variable, path within it).
    Local(VarId, Vec<PathElem>),
    /// A borrow of a temporary value (e.g. `&String::from("x")` passed
    /// to a function whose result is stored). The temporary dies at the
    /// end of the statement.
    Temp,
    /// The reference came from somewhere the checker cannot track (a call
    /// returning a reference with no usable origin, a double deref, ...).
    /// Treated conservatively wherever it escapes.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Use analysis: walk the function, record last uses, declare
    /// variables — no enforcement, never errors.
    Analyze,
    /// Enforcement: walk the function again and report borrow errors.
    Check,
}

/// How an expression's value is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ctx {
    /// The value is moved out and used elsewhere (stored, returned, or
    /// passed to a function).
    Move,
    /// The value is only read (condition, binary operand, `println!`
    /// argument, ...).
    Read,
    /// The value is evaluated and then dropped at the end of the
    /// statement (an expression statement). Moves still happen, but
    /// borrows created in it do not escape anywhere.
    Drop,
}

/// Where a checked value ends up. Controls what happens to the loans of a
/// reference moved or copied into the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dest {
    /// Consumed within the statement (call argument, condition, ...): a
    /// moved borrower's loan lives only until the end of the statement.
    Transient,
    /// Stored into this variable: a moved borrower's loan is transferred
    /// to it, a copied borrower's loan is duplicated into it.
    Var(VarId),
    /// Stored through a deref into a slot whose owner is unknown: the
    /// loan is kept alive for the rest of the function (conservative).
    Escaped,
}

/// Who a loan is borrowed by; decides when the loan ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Borrower {
    Var(VarId),
    /// Ends at the end of the current statement.
    Transient,
    /// Never ends (until the function ends).
    Escaped,
}

/// v4.12.3: what a point of the function knows about borrows and moves:
/// the live loans, and for every variable its moved state and origins.
/// Branches start from a copy of it and the copies are united after.
#[derive(Debug, Clone)]
struct FlowState {
    loans: Vec<Loan>,
    vars: HashMap<VarId, (bool, usize, Vec<Origin>)>,
}

/// v4.12.3: the states that leave the body of an enclosing loop early.
#[derive(Debug, Default)]
struct LoopExits {
    breaks: Vec<FlowState>,
    continues: Vec<FlowState>,
}

/// v4.12.3: rounds after which a loop body is not walked again even
/// though its loans still grow (`cur = &(*cur).next` never settles).
const MAX_LOOP_ROUNDS: usize = 10;

/// One active borrow: the place it borrows, whether it is mutable, and
/// who holds it.
#[derive(Debug, Clone)]
struct Loan {
    root: VarId,
    path: Vec<PathElem>,
    mutable: bool,
    borrower: Borrower,
    /// The variable this loan was created by reborrowing through, if
    /// any. A loan derived from `v` does not conflict with a new borrow
    /// created by reborrowing through `v` (or through a variable derived
    /// from `v`) — the new borrow is derived from it, not competing
    /// with it.
    derived_from: Option<VarId>,
    /// A "freeze" loan: created when reborrowing through a `&mut` to
    /// stop the original reference from being moved/copied while the
    /// reborrow is live. It borrows the reference variable itself, not
    /// its referent.
    freeze: bool,
    line: usize,
    /// v4.12.1: creation order (`BChecker::next_loan`). A transient
    /// loan older than the block being checked belongs to an enclosing
    /// expression that is still being evaluated, so the statements of
    /// the block must not end it.
    born: usize,
}

impl Loan {
    /// v4.12.3: the same borrow held by the same holder, wherever it was
    /// created.
    fn same(&self, o: &Loan) -> bool {
        self.root == o.root
            && self.borrower == o.borrower
            && self.mutable == o.mutable
            && self.freeze == o.freeze
            && self.derived_from == o.derived_from
            && self.path == o.path
    }

    fn borrower_as_var(&self) -> Option<VarId> {
        match self.borrower {
            Borrower::Var(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct VarState {
    name: String,
    ty: Ty,
    /// Scope depth at declaration (`scopes.len()` then): parameters are
    /// depth 1, the function body is depth 2, each nested block one more.
    depth: usize,
    moved: bool,
    moved_line: usize,
    /// Whether this variable is a `for`-loop variable iterating
    /// over non-`Copy` elements by value: the variable borrows an
    /// element owned by the collection, so moving it out of the
    /// loop would leave the collection owning a moved value
    /// (double free on drop). `for x in v` over `Vec<String>` is
    /// the case that needs this (Phase 7).
    no_move: bool,
    /// v4.11: a closure capture binding inside the closure body:
    /// borrowed from the environment, read-only, never moved
    /// out (docs/design/V4.11.md §2.1).
    capture: bool,
    /// Origins of the reference(s) this variable may hold. Only
    /// meaningful when the type contains a reference; empty means "holds
    /// no reference to a local" (a plain value, or a reference to a
    /// constant). Unknown origins are listed explicitly as
    /// `Origin::Unknown`.
    borrow_of: Vec<Origin>,
    /// v4.12.3: the innermost loop around the declaration.
    in_loop: usize,
}

/// The resolution of a place expression: the variable(s) it may refer to
/// (usually one), the path within each, and the variables dereferenced
/// along the way (whose own uses must be checked).
#[derive(Debug, Clone, Default)]
struct PlaceRes {
    /// (root variable, path within it) pairs; empty when the place is
    /// not trackable (a temporary, a call result, a constant, ...).
    roots: Vec<(VarId, Vec<PathElem>)>,
    /// Variables dereferenced while resolving the place.
    intermediates: Vec<VarId>,
}

/// v4.12.3: one use of a variable (Analyze pass).
#[derive(Debug, Clone, Copy)]
struct Use {
    seq: usize,
    /// The innermost loop around it.
    in_loop: usize,
    /// `x = value;` as a statement of the loop body itself: whatever `x`
    /// held before is gone on every path through here.
    replaces: bool,
}

/// v4.12.3: a loop, for the liveness query.
#[derive(Debug, Clone, Default)]
struct LoopInfo {
    parent: usize,
    /// Scope depth of the body's own statements (0: not in the body).
    depth: usize,
    /// First sequence number after the loop.
    end: usize,
    /// Where a `break` or `continue` leaves this loop's body.
    jumps: Vec<usize>,
}

struct BChecker<'a> {
    prog: &'a Program,
    info: &'a ProgramInfo,
    /// Trait declarations of the program, by trait name (v1.1).
    traits: HashMap<String, Vec<TraitMethod>>,
    /// Type parameters of the function currently being checked, and
    /// their bounds (v1.1) — for resolving trait calls on a `T`
    /// receiver.
    cur_type_params: Vec<String>,
    cur_bounds: HashMap<String, Vec<String>>,
    mode: Mode,
    scopes: Vec<HashMap<String, VarId>>,
    vars: HashMap<VarId, VarState>,
    next_var: VarId,
    /// Statement sequence number, incremented per statement in walk
    /// order. Identical in both passes, so `uses` (recorded in the
    /// Analyze pass) lines up with the Check pass.
    seq: usize,
    /// Scope depth at the start of the innermost statement being checked
    /// (used for the "borrow of a temporary must not outlive the
    /// statement" rule).
    stmt_depth: usize,
    cur_line: usize,
    cur_fn: String,
    /// LSP (§6.5): file of the function currently being checked,
    /// from `Program::item_files`.
    cur_file: Option<std::path::PathBuf>,
    /// v4.12.3: every use of each variable, in walk order (Analyze
    /// pass). A variable never used has no entry.
    uses: HashMap<VarId, Vec<Use>>,
    loans: Vec<Loan>,
    /// v4.12.1: the `born` number of the next loan.
    next_loan: usize,
    /// v4.12.1: `next_loan` when the innermost open block was entered.
    loan_floor: usize,
    /// v4.12.3: every loop of the function in walk order, filled by the
    /// Analyze pass. Entry 0 is the function body itself.
    loops: Vec<LoopInfo>,
    /// The innermost loop being walked, and the number of the next one.
    cur_loop: usize,
    next_loop: usize,
    /// v4.12.3: type parameter names of every generic function.
    fn_tparams: HashMap<String, Vec<String>>,
    /// v4.12.3: loans of the variable being assigned, set aside while
    /// the new value is checked: `r = id(r)` still borrows what the old
    /// `r` borrowed.
    replaced: Vec<Loan>,
    /// v4.12.3: the code being walked is behind a `return`, `break` or
    /// `continue`, so its state does not reach the next merge.
    diverged: bool,
    /// v4.12.3: one entry per enclosing loop (Check pass).
    loop_exits: Vec<LoopExits>,
}

fn stmt_line(stmt: &Stmt) -> Option<usize> {
    match stmt {
        Stmt::Let { line, .. } => Some(*line),
        Stmt::LetTuple { line, .. } => Some(*line),
        Stmt::Return(_, line) => Some(*line),
        Stmt::Expr(_, _, line) => Some(*line),
        Stmt::Assign { line, .. } => Some(*line),
        Stmt::Break | Stmt::Continue => None,
    }
}

impl<'a> BChecker<'a> {
    fn new(prog: &'a Program, info: &'a ProgramInfo) -> Self {
        // v1.1: collect the trait declarations (kept in the
        // program by the expansion pass) for trait-call
        // resolution.
        let mut traits: HashMap<String, Vec<TraitMethod>> = HashMap::new();
        for item in &prog.items {
            if let Item::Trait { name, methods, .. } = item {
                traits.insert(name.clone(), methods.clone());
            }
        }
        let mut fn_tparams = HashMap::new();
        for item in &prog.items {
            if let Item::Fn(f) = item {
                if !f.type_params.is_empty() {
                    fn_tparams.insert(
                        f.name.clone(),
                        crate::ast::type_param_names(&f.type_params),
                    );
                }
            }
        }
        BChecker {
            prog,
            info,
            traits,
            cur_type_params: Vec::new(),
            cur_bounds: HashMap::new(),
            mode: Mode::Analyze,
            scopes: Vec::new(),
            vars: HashMap::new(),
            next_var: 0,
            seq: 0,
            stmt_depth: 1,
            cur_line: 1,
            cur_fn: String::new(),
            cur_file: None,
            uses: HashMap::new(),
            loans: Vec::new(),
            next_loan: 0,
            loan_floor: 0,
            loops: Vec::new(),
            cur_loop: 0,
            next_loop: 1,
            fn_tparams,
            replaced: Vec::new(),
            diverged: false,
            loop_exits: Vec::new(),
        }
    }

    fn err<T>(&self, message: String) -> Result<T, BorrowError> {
        let mut e = BorrowError::new(message, self.cur_line);
        e.file = self.cur_file.clone();
        Err(e)
    }

    // ---------- program / functions ----------

    fn check_program(&mut self) -> Result<(), BorrowError> {
        for item in &self.prog.items {
            if let Item::Fn(f) = item {
                self.check_fn(f)?;
            }
        }
        Ok(())
    }

    /// Check one function: first a use-analysis pass (records `uses`
    /// of every variable), then the enforcement pass. Both passes walk
    /// the function in exactly the same order, so variable ids and
    /// statement sequence numbers line up.
    fn check_fn(&mut self, f: &FnItem) -> Result<(), BorrowError> {
        self.uses = HashMap::new();
        self.loops = vec![LoopInfo { depth: 2, ..LoopInfo::default() }];
        self.reset_fn(f);
        self.mode = Mode::Analyze;
        self.walk_fn_body(f)?;
        self.reset_fn(f);
        self.mode = Mode::Check;
        self.walk_fn_body(f)
    }

    fn reset_fn(&mut self, f: &FnItem) {
        self.scopes = vec![HashMap::new()];
        self.vars = HashMap::new();
        self.next_var = 0;
        self.seq = 0;
        self.stmt_depth = 1;
        self.cur_line = f.line;
        self.cur_fn = f.name.clone();
        self.cur_file = self.prog.item_files.get(&f.name).cloned();
        // v1.1: the type parameters (and their bounds) of the
        // function being checked, for trait calls on a `T` receiver.
        self.cur_type_params =
            crate::ast::type_param_names(&f.type_params);
        self.cur_bounds = f
            .type_params
            .iter()
            .map(|tp| (tp.name.clone(), tp.bounds.clone()))
            .collect();
        self.loans = Vec::new();
        self.next_loan = 0;
        self.loan_floor = 0;
        self.cur_loop = 0;
        self.next_loop = 1;
        self.replaced = Vec::new();
        self.diverged = false;
        self.loop_exits = Vec::new();
    }

    /// Walk a function body, mirroring the type checker's scope
    /// discipline: parameters are declared in the function scope (depth
    /// 1), then the body block pushes one more level.
    fn walk_fn_body(&mut self, f: &FnItem) -> Result<(), BorrowError> {
        let sig = self
            .info
            .fns
            .get(&f.name)
            .cloned()
            .unwrap_or(FnSigInfo {
                params: vec![],
                ret: Ty::Error,
            });
        for (pname, _) in &sig.params {
            let id = self.declare(pname);
            // A parameter of reference type borrows its referent from
            // the caller; a parameter whose type merely contains a
            // reference borrows (conservatively) from itself.
            if let Some(state) = self.vars.get_mut(&id) {
                if matches!(state.ty, Ty::Ref { .. }) {
                    state.borrow_of =
                        vec![Origin::Local(id, vec![PathElem::Deref])];
                } else if contains_ref(&state.ty) {
                    state.borrow_of =
                        vec![Origin::Local(id, vec![PathElem::Deref])];
                }
            }
        }
        // The body block's value is the function's return value.
        self.check_block_ctx(&f.body, Dest::Transient, Some(Ctx::Move), EscapeCtx::Return)
    }

    // ---------- scopes / variables ----------

    /// Declare a variable (assigning it a fresh id) without binding its
    /// name yet. `let` uses this so the initializer is checked before the
    /// new name comes into scope (shadowing: `let x = x + 1;` reads the
    /// outer `x`).
    fn declare_unbound(&mut self, name: &str) -> VarId {
        let depth = self.scopes.len();
        let ty = self.lookup_var_type(name, depth);
        let id = self.next_var;
        self.next_var += 1;
        // A reference-typed variable starts with an unknown origin; the
        // initializer / binding overwrites it with the real origins.
        let borrow_of = if contains_ref(&ty) {
            vec![Origin::Unknown]
        } else {
            vec![]
        };
        self.vars.insert(
            id,
            VarState {
                name: name.to_string(),
                ty,
                depth,
                moved: false,
                moved_line: 0,
                no_move: false,
                capture: false,
                borrow_of,
                in_loop: self.cur_loop,
            },
        );
        id
    }

    fn bind(&mut self, name: &str, id: VarId) {
        if let Some(scope) = self.scopes.last_mut() {
            // A shadowed variable lives on until its scope ends: keep
            // it there under a name no source can look up.
            if let Some(old) = scope.insert(name.to_string(), id) {
                scope.insert(format!("{name}#{old}"), old);
            }
        }
    }

    /// Declare and bind immediately (parameters, `for` variables, match
    /// bindings).
    fn declare(&mut self, name: &str) -> VarId {
        let id = self.declare_unbound(name);
        self.bind(name, id);
        id
    }

    fn lookup_var(&self, name: &str) -> Option<VarId> {
        self.scopes
            .iter()
            .rev()
            .find_map(|s| s.get(name).copied())
    }

    /// The type checker's recorded type for a declaration, by (function,
    /// name, scope depth). Falls back to the deepest declaration of the
    /// name at or above the depth, so a small drift in scope discipline
    /// degrades gracefully instead of failing the lookup outright.
    fn lookup_var_type(&self, name: &str, depth: usize) -> Ty {
        if let Some(ty) = self.info.var_types.get(&(self.cur_fn.clone(), name.to_string(), depth)) {
            return ty.clone();
        }
        let mut best: Option<(usize, Ty)> = None;
        for ((f, n, d), ty) in &self.info.var_types {
            if f == &self.cur_fn && n == name && *d <= depth {
                if best.as_ref().map_or(true, |(bd, _)| *d > *bd) {
                    best = Some((*d, ty.clone()));
                }
            }
        }
        if let Some((_, ty)) = best {
            return ty;
        }
        for ((f, n, _), ty) in &self.info.var_types {
            if f == &self.cur_fn && n == name {
                return ty.clone();
            }
        }
        Ty::Error
    }

    // ---------- liveness ----------

    /// Record a use of a variable (Analyze pass only).
    fn record_use(&mut self, id: VarId) {
        self.record(id, false);
    }

    fn record(&mut self, id: VarId, replaces: bool) {
        if self.mode != Mode::Analyze {
            return;
        }
        let (seq, in_loop) = (self.seq, self.cur_loop);
        self.uses.entry(id).or_default().push(Use { seq, in_loop, replaces });
    }

    /// v4.12.3: may the value `var` holds now still be read by the code
    /// from sequence number `from` on? A read counts, unless the variable
    /// is given a new value first. At the end of a loop body the code
    /// goes on both at the loop's start and after it.
    fn is_live(&self, var: VarId, from: usize) -> bool {
        let Some(uses) = self.uses.get(&var) else {
            return false;
        };
        let home = self.vars.get(&var).map_or(0, |v| v.in_loop);
        let mut from = from;
        let mut l = self.cur_loop;
        loop {
            match self.scan_uses(uses, l, from) {
                Some(live) => return live,
                // A variable of the loop body itself is a new one every
                // time round.
                None if l == home || l == 0 => return false,
                None => {}
            }
            if self.scan_uses(uses, l, 0) == Some(true) {
                return true;
            }
            from = self.loops[l].end;
            l = self.loops[l].parent;
        }
    }

    /// The first thing that happens to a variable inside loop `l` from
    /// `from` on: `Some(true)` a read, `Some(false)` a new value, `None`
    /// neither.
    fn scan_uses(&self, uses: &[Use], l: usize, from: usize) -> Option<bool> {
        for u in uses {
            if u.seq < from {
                continue;
            }
            if !u.replaces {
                if self.loop_within(u.in_loop, l) {
                    return Some(true);
                }
            } else if u.in_loop == l
                && !self.loops[l].jumps.iter().any(|j| *j >= from && *j <= u.seq)
            {
                return Some(false);
            }
        }
        None
    }

    /// Is loop `inner` the loop `outer`, or somewhere inside it?
    fn loop_within(&self, inner: usize, outer: usize) -> bool {
        let mut l = inner;
        while l > outer {
            l = self.loops[l].parent;
        }
        l == outer
    }

    /// Drop every loan whose holder is no longer live at the current
    /// statement, and every transient loan from a previous statement.
    /// Runs at the start of each statement, in the Check pass only.
    fn kill_dead_loans(&mut self) {
        if self.mode != Mode::Check {
            return;
        }
        let floor = self.loan_floor;
        let mut loans = std::mem::take(&mut self.loans);
        loans.retain(|loan| match loan.borrower {
            Borrower::Var(v) => self.is_live(v, self.seq),
            Borrower::Transient => loan.born < floor,
            Borrower::Escaped => true,
        });
        self.loans = loans;
    }

    /// v4.12.1: end the transient loans created since `mark` (a value of
    /// `next_loan`) and return them.
    fn take_transient_since(&mut self, mark: usize) -> Vec<Loan> {
        let (taken, kept) = std::mem::take(&mut self.loans)
            .into_iter()
            .partition(|l| {
                l.born >= mark && matches!(l.borrower, Borrower::Transient)
            });
        self.loans = kept;
        taken
    }

    /// v1.1 (DOGFOOD item 1): `if`/`match` are flow-sensitive: each
    /// branch starts from the state before the branch, so a move in one
    /// branch does not poison a use in the other. v4.12.3: the same
    /// holds for loans and origins.
    fn flow_state(&self) -> FlowState {
        FlowState {
            loans: self.loans.clone(),
            vars: self
                .vars
                .iter()
                .map(|(id, v)| {
                    (*id, (v.moved, v.moved_line, v.borrow_of.clone()))
                })
                .collect(),
        }
    }

    fn set_flow_state(&mut self, st: &FlowState) {
        self.loans = st.loans.clone();
        for (id, (moved, line, origins)) in &st.vars {
            if let Some(v) = self.vars.get_mut(id) {
                v.moved = *moved;
                v.moved_line = *line;
                v.borrow_of = origins.clone();
            }
        }
    }

    /// Unite `from` into `into`: a variable is moved when it was moved on
    /// ANY path (a maybe-moved value counts as moved, like Rust; the
    /// reported line is the earliest one), and a loan or an origin of any
    /// path may still be held. Loans of scopes that are already closed
    /// (`break` jumps out of them) are left behind. True if `into` grew.
    fn unite_flow(&self, into: &mut FlowState, from: &FlowState) -> bool {
        let depth = self.scopes.len();
        let open = |id: &VarId| {
            self.vars.get(id).map_or(false, |v| v.depth <= depth)
        };
        let mut grew = false;
        for l in &from.loans {
            if !open(&l.root)
                || l.borrower_as_var().map_or(false, |b| !open(&b))
                || into.loans.iter().any(|o| o.same(l))
            {
                continue;
            }
            grew = grew || !matches!(l.borrower, Borrower::Transient);
            into.loans.push(l.clone());
        }
        for (id, (moved, line, origins)) in &from.vars {
            if !open(id) {
                continue;
            }
            let Some(e) = into.vars.get_mut(id) else {
                continue;
            };
            if *moved && (!e.0 || *line < e.1) {
                grew = grew || !e.0;
                e.0 = true;
                e.1 = *line;
            }
            for o in origins {
                if !e.2.contains(o) {
                    e.2.push(o.clone());
                    grew = true;
                }
            }
        }
        grew
    }

    /// The state after an `if`/`match`: `outs` holds the end of every
    /// branch and whether it diverged. A branch that left by `return`,
    /// `break` or `continue` keeps its moves (as before v4.12.3) but not
    /// its loans, unless every branch left. A variable moved before and
    /// assigned again in every branch is live again.
    fn join_flow(&mut self, before: &FlowState, outs: Vec<(FlowState, bool)>) {
        let all_left = outs.iter().all(|(_, d)| *d);
        let mut joined = FlowState {
            loans: Vec::new(),
            vars: before
                .vars
                .keys()
                .map(|id| (*id, (false, 0, Vec::new())))
                .collect(),
        };
        for (mut st, left) in outs {
            if left && !all_left {
                st.loans.clear();
                for v in st.vars.values_mut() {
                    v.2.clear();
                }
            }
            self.unite_flow(&mut joined, &st);
        }
        self.set_flow_state(&joined);
        self.diverged = all_left;
    }

    /// v4.12.3: a loop body runs again after its own end, so what the end
    /// (or a `continue`) leaves borrowed or moved is there at its start.
    /// Walk it until that adds nothing. `cond` is the `while` condition;
    /// `endless` is a `loop`, which only ends by `break`.
    fn check_loop_body(
        &mut self,
        cond: Option<&Expr>,
        body: &[Stmt],
        endless: bool,
    ) -> Result<(), BorrowError> {
        let outer_left = self.diverged;
        let (seq, next_var, next_loop) =
            (self.seq, self.next_var, self.next_loop);
        let mut slice_moves: Vec<(VarId, usize)> = Vec::new();
        let mut head = self.flow_state();
        let mut rounds = 0;
        loop {
            self.diverged = false;
            self.loop_exits.push(LoopExits::default());
            if let Some(c) = cond {
                let mark = self.next_loan;
                self.check_expr(c, Ctx::Read, Dest::Transient)?;
                self.take_transient_since(mark);
            }
            if self.mode == Mode::Analyze {
                self.loops[self.cur_loop].depth = self.scopes.len() + 1;
            }
            self.check_block(body, Dest::Transient, None)?;
            let exits = self.loop_exits.pop().unwrap_or_default();
            if self.mode != Mode::Check {
                break;
            }
            let mut next = head.clone();
            let mut grew = false;
            let mut exits = exits;
            if !self.diverged {
                let mut end = self.flow_state();
                self.forgive_slices(&head, &mut end, &mut slice_moves);
                grew = self.unite_flow(&mut next, &end);
            }
            for st in &mut exits.continues {
                self.forgive_slices(&head, st, &mut slice_moves);
                grew = self.unite_flow(&mut next, st) || grew;
            }
            rounds += 1;
            if grew && rounds < MAX_LOOP_ROUNDS {
                self.set_flow_state(&next);
                head = next;
                self.seq = seq;
                self.next_var = next_var;
                self.next_loop = next_loop;
                continue;
            }
            // After the loop: every `break`, and the head too unless the
            // loop is endless.
            let mut out: Option<FlowState> =
                if endless && !exits.breaks.is_empty() { None } else { Some(next) };
            for st in exits.breaks {
                match &mut out {
                    Some(o) => {
                        self.unite_flow(o, &st);
                    }
                    None => {
                        let mut o = FlowState {
                            loans: Vec::new(),
                            vars: head
                                .vars
                                .iter()
                                .map(|(id, _)| (*id, (false, 0, Vec::new())))
                                .collect(),
                        };
                        self.unite_flow(&mut o, &st);
                        out = Some(o);
                    }
                }
            }
            if let Some(mut o) = out {
                for (id, line) in slice_moves {
                    if let Some(v) = o.vars.get_mut(&id) {
                        if !v.0 {
                            v.0 = true;
                            v.1 = line;
                        }
                    }
                }
                self.set_flow_state(&o);
            }
            break;
        }
        self.diverged = outer_left;
        Ok(())
    }

    /// A slice moved in a loop body may be moved again the next time
    /// round, as before v4.12.3: every consumer gets its own box, so
    /// nothing is freed twice. It still counts as moved after the loop.
    fn forgive_slices(
        &self,
        head: &FlowState,
        st: &mut FlowState,
        moves: &mut Vec<(VarId, usize)>,
    ) {
        for (id, v) in st.vars.iter_mut() {
            let slice = self.vars.get(id).map_or(false, |x| {
                matches!(&x.ty, Ty::Ref { mutable: false, inner }
                    if matches!(inner.as_ref(), Ty::Slice(_)))
            });
            if v.0 && slice && !head.vars.get(id).map_or(true, |h| h.0) {
                if !moves.iter().any(|(m, _)| m == id) {
                    moves.push((*id, v.1));
                }
                v.0 = false;
            }
        }
    }

    /// Pop the innermost scope. In the Check pass, a loan whose borrowed
    /// place dies with this scope while its holder lives on is an error
    /// ("borrowed value does not live long enough"); loans that die with
    /// the scope are dropped.
    /// Whether a value of type `ty` keeps something borrowed.
    fn carries_borrow(&self, ty: &Ty) -> bool {
        contains_ref(ty) || holds_guard(self.info, ty)
    }

    fn is_guard(&self, id: VarId) -> bool {
        self.vars.get(&id).map_or(false, |v| holds_guard(self.info, &v.ty))
    }

    fn pop_scope(&mut self) -> Result<(), BorrowError> {
        let scope_depth = self.scopes.len();
        let dying: HashSet<VarId> = self
            .scopes
            .last()
            .map(|s| s.values().copied().collect())
            .unwrap_or_default();
        if self.mode == Mode::Check {
            for loan in &self.loans {
                if dying.contains(&loan.root) {
                    if let Borrower::Var(b) = loan.borrower {
                        if let Some(bstate) = self.vars.get(&b) {
                            if bstate.depth < scope_depth {
                                let name = self
                                    .vars
                                    .get(&loan.root)
                                    .map(|v| v.name.clone())
                                    .unwrap_or_default();
                                return self.err(format!(
                                    "borrowed value `{name}` does not live long enough"
                                ));
                            }
                        }
                    }
                }
            }
        }
        if self.mode == Mode::Analyze {
            // v1.2: a guard variable's loan must survive until its
            // scope ends (the IR unlocks a guard at scope end, not
            // at its last use). Record one more use here, so
            // `kill_dead_loans` keeps the loan alive through the
            // rest of the scope.
            for v in &dying {
                if self.is_guard(*v) {
                    self.record_use(*v);
                }
            }
        }
        self.loans.retain(|l| {
            !dying.contains(&l.root)
                && !matches!(l.borrower, Borrower::Var(b) if dying.contains(&b))
        });
        self.scopes.pop();
        Ok(())
    }
}

impl<'a> BChecker<'a> {
    // ---------- type helpers ----------

    /// Shallow type of an expression, from the type checker's tables
    /// (variable types, function signatures, struct definitions) plus the
    /// expression's own shape. Only used for Copy-vs-Move classification
    /// and for field/index/deref element types; the type checker has
    /// already validated every type, so `Ty::Error` here just means
    /// "unknown, be lenient".
    fn expr_ty(&self, e: &Expr) -> Ty {
        match e {
            Expr::Int(s) => {
                let (_, suffix) = split_suffix(s);
                match suffix {
                    Some(suf) => match crate::typecheck::IntTy::from_name(suf) {
                        Some(t) => Ty::Int(t),
                        None => Ty::Error,
                    },
                    None => Ty::Int(crate::typecheck::IntTy::I32),
                }
            }
            Expr::Float(s) => {
                let (_, suffix) = split_suffix(s);
                match suffix {
                    Some(suf) => match crate::typecheck::FloatTy::from_name(suf) {
                        Some(t) => Ty::Float(t),
                        None => Ty::Error,
                    },
                    None => Ty::Float(crate::typecheck::FloatTy::F64),
                }
            }
            Expr::Str(_) => Ty::Ref {
                mutable: false,
                inner: Box::new(Ty::Str),
            },
            Expr::Char(_) => Ty::Char,
            Expr::Bool(_) => Ty::Bool,
            Expr::Ident(name) => {
                if let Some(id) = self.lookup_var(name) {
                    return self.vars.get(&id).map(|v| v.ty.clone()).unwrap_or(Ty::Error);
                }
                self.info.consts.get(name).cloned().unwrap_or(Ty::Error)
            }
            Expr::Tuple(elems) => {
                Ty::Tuple(elems.iter().map(|e| self.expr_ty(e)).collect())
            }
            Expr::Array(elems) => {
                let t = elems
                    .first()
                    .map(|e| self.expr_ty(e))
                    .unwrap_or(Ty::Error);
                Ty::Array(Box::new(t), Some(elems.len()))
            }
            Expr::Unary { op, expr } => match op {
                UnOp::Neg | UnOp::Not => self.expr_ty(expr),
                UnOp::Deref => match self.expr_ty(expr) {
                    Ty::Ref { inner, .. } | Ty::Box(inner) => *inner,
                    // v1.2: `*guard` is the mutex's protected value.
                    Ty::Named(n, a) if n == "MutexGuard" && a.len() == 1 => {
                        a[0].clone()
                    }
                    _ => Ty::Error,
                },
                // Phase 5b: `&v` / `&arr` is a slice `&[T]`, and
                // reborrowing a reference is the reference itself
                // (v1.1 — mirrors the type checker's `&` collapse).
                UnOp::Ref => {
                    let inner = self.expr_ty(expr);
                    match inner {
                        Ty::Vec(elem) | Ty::Array(elem, _) => Ty::Ref {
                            mutable: false,
                            inner: Box::new(Ty::Slice(elem)),
                        },
                        Ty::Ref { inner, .. } => Ty::Ref {
                            mutable: false,
                            inner,
                        },
                        _ => Ty::Ref {
                            mutable: false,
                            inner: Box::new(inner),
                        },
                    }
                }
                UnOp::RefMut => {
                    let inner = self.expr_ty(expr);
                    let inner = match inner {
                        Ty::Vec(elem) | Ty::Array(elem, _) => Ty::Slice(elem),
                        // v1.1: reborrowing a `&mut T` is the
                        // reference itself (mirrors the type checker).
                        Ty::Ref { inner, .. } => *inner,
                        _ => inner,
                    };
                    Ty::Ref {
                        mutable: true,
                        inner: Box::new(inner),
                    }
                }
            },
            Expr::Binary { op, left, .. } => match op {
                BinOp::And
                | BinOp::Or
                | BinOp::Eq
                | BinOp::NotEq
                | BinOp::Lt
                | BinOp::LtEq
                | BinOp::Gt
                | BinOp::GtEq => Ty::Bool,
                _ => self.expr_ty(left),
            },
            Expr::Call { callee, args } => {
                if let Expr::Ident(name) = callee.as_ref() {
                    match name.as_str() {
                        "println!" | "print!" | "eprintln!" | "eprint!" => return Ty::Unit,
                        "panic!" => return Ty::Never,
                        // v4.5: assert macros return `()`;
                        // run_capture returns an exit code.
                        "assert!" | "assert_eq!" => return Ty::Unit,
                        "std::process::run_capture"
                        | "std::process::exit" => {
                            return Ty::Int(crate::typecheck::IntTy::I32);
                        }
                        "std::process::id" | "__ferra_io_open" => {
                            return Ty::Int(crate::typecheck::IntTy::I64);
                        }
                        "std::process::spawn" | "std::process::wait" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![
                                    Ty::Int(crate::typecheck::IntTy::I64),
                                    Ty::String,
                                ],
                            );
                        }
                        "std::process::spawn_pipe" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![
                                    Ty::Tuple(vec![
                                        Ty::Int(crate::typecheck::IntTy::I64),
                                        Ty::Int(crate::typecheck::IntTy::I32),
                                    ]),
                                    Ty::String,
                                ],
                            );
                        }
                        "std::io::write_fd" | "std::io::close_fd" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![Ty::Unit, Ty::String],
                            );
                        }
                        // B0b: `format!` builds a `String`; the
                        // `std::fs` builtins return `Result`s (and
                        // `std::env::args` a `Vec<String>`).
                        "format!" => return Ty::String,
                        "std::env::args" => {
                            return Ty::Vec(Box::new(Ty::String));
                        }
                        "std::fs::read_to_string"
                        | "std::env::current_dir"
                        | "std::io::read_stdin_line"
                        | "std::io::read_stdin_bytes"
                        | "std::io::read_fd" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![Ty::String, Ty::String],
                            );
                        }
                        // `std::net` (docs/design/NET.md §1.1): the socket
                        // associated functions return `Result`s
                        // over the handle types (all `Move`, so
                        // the exact inner type matters for
                        // move tracking — a stream moved into
                        // `spawn` must be marked moved).
                        "std::net::TcpListener::bind" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![
                                    Ty::Named("TcpListener".to_string(), vec![]),
                                    Ty::String,
                                ],
                            );
                        }
                        "std::net::TcpStream::connect" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![
                                    Ty::Named("TcpStream".to_string(), vec![]),
                                    Ty::String,
                                ],
                            );
                        }
                        "std::net::UdpSocket::bind" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![
                                    Ty::Named("UdpSocket".to_string(), vec![]),
                                    Ty::String,
                                ],
                            );
                        }
                        // `std::net` (docs/design/NET.md §1.7):
                        // `String::from_utf8` moves the bytes in
                        // and returns `Result<String, String>`.
                        "String::from_utf8" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![Ty::String, Ty::String],
                            );
                        }
                        // v2.0 port (P0): `read_dir` lists entry names.
                        "std::fs::read_dir" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![Ty::Vec(Box::new(Ty::String)), Ty::String],
                            );
                        }
                        "std::fs::write"
                        | "std::fs::write_bytes"
                        | "std::fs::append"
                        | "std::fs::append_bytes"
                        | "std::fs::set_executable"
                        | "std::fs::create_dir_all"
                        | "std::fs::remove_file"
                        | "std::fs::remove_dir" => {
                            return Ty::Named(
                                "Result".to_string(),
                                vec![Ty::Unit, Ty::String],
                            );
                        }
                        "vec!" => {
                            let t = args
                                .first()
                                .map(|a| self.expr_ty(a))
                                .unwrap_or(Ty::Error);
                            return Ty::Vec(Box::new(t));
                        }
                        "String::from" | "String::new" | "String::with_capacity" => return Ty::String,
                        // Phase 5b: `Vec::new()` has type `Vec<T>` with
                        // an unknown element type (the type checker
                        // knows the real one); `Vec<_>` is never Copy,
                        // so a moved Vec is still tracked as moved.
                        "Vec::new" => {
                            return Ty::Vec(Box::new(Ty::Error));
                        }
                        // B0c (G-10): `HashMap::new()` has type
                        // `HashMap<String, V>` with an unknown value
                        // type (the type checker knows the real one).
                        "HashMap::new" => {
                            return Ty::Named(
                                "HashMap".to_string(),
                                vec![Ty::String, Ty::Error],
                            );
                        }
                        // Phase 5a: `Box::new(v)` has type `Box<T>`.
                        "Box::new" => {
                            let t = args
                                .first()
                                .map(|a| self.expr_ty(a))
                                .unwrap_or(Ty::Error);
                            return Ty::Box(Box::new(t));
                        }
                        // v1.2: `Mutex::new(v)` has type `Mutex<T>`.
                        "Mutex::new" => {
                            let t = args
                                .first()
                                .map(|a| self.expr_ty(a))
                                .unwrap_or(Ty::Error);
                            return Ty::Named("Mutex".to_string(), vec![t]);
                        }
                        // v1.2: `std::thread::spawn(f, arg)` returns
                        // `JoinHandle<T>` where `T` is `f`'s return
                        // type (from the type checker's signatures).
                        "std::thread::spawn" => {
                            let fname = match args.first() {
                                Some(Expr::Ident(n)) => n.clone(),
                                _ => return Ty::Error,
                            };
                            return match self.info.fns.get(&fname) {
                                Some(sig) => Ty::Named(
                                    "JoinHandle".to_string(),
                                    vec![sig.ret.clone()],
                                ),
                                None => Ty::Error,
                            };
                        }
                        // v1.3: `std::sync::mpsc::channel(cap)` —
                        // the payload type is unknowable here (it
                        // comes from the expected type, which the
                        // borrow checker does not track), so the
                        // element is `Ty::Error`, like `Vec::new`
                        // above. Both handles are `Move`, so the
                        // placeholder never affects move tracking.
                        "std::sync::mpsc::channel" => {
                            return Ty::Tuple(vec![
                                Ty::Named(
                                    "Sender".to_string(),
                                    vec![Ty::Error],
                                ),
                                Ty::Named(
                                    "Receiver".to_string(),
                                    vec![Ty::Error],
                                ),
                            ]);
                        }
                        // v3.2: `std::thread::scope(f, &x)` returns
                        // `T`, the thread function's return type.
                        "std::thread::scope" => {
                            let fname = match args.first() {
                                Some(Expr::Ident(n)) => n.clone(),
                                _ => return Ty::Error,
                            };
                            return match self.info.fns.get(&fname) {
                                Some(sig) => sig.ret.clone(),
                                None => Ty::Error,
                            };
                        }
                        // v3.2: the atomic constructors return the
                        // atomic type; `sleep` / `yield_now` return
                        // `()`; `unbounded_channel` is the
                        // `channel()` shape; `select` returns
                        // `(i32, Option<T>)` with an unknowable `T`
                        // (like `channel()`'s `Ty::Error` above).
                        "std::sync::atomic::AtomicBool::new" => {
                            return Ty::Named(
                                "AtomicBool".to_string(),
                                vec![],
                            );
                        }
                        "std::sync::atomic::AtomicI32::new" => {
                            return Ty::Named(
                                "AtomicI32".to_string(),
                                vec![],
                            );
                        }
                        "std::sync::atomic::AtomicUsize::new" => {
                            return Ty::Named(
                                "AtomicUsize".to_string(),
                                vec![],
                            );
                        }
                        "std::thread::sleep" | "std::thread::yield_now" => {
                            return Ty::Unit;
                        }
                        // v4.6: `std::time` returns plain integers
                        // (and one integer tuple) — all Copy.
                        "std::time::unix_now"
                        | "std::time::unix_now_millis"
                        | "std::time::monotonic_nanos"
                        | "std::time::elapsed_nanos"
                        | "std::time::elapsed_millis" => {
                            return Ty::Int(crate::typecheck::IntTy::I64);
                        }
                        "std::time::unix_now_parts" => {
                            return Ty::Tuple(vec![
                                Ty::Int(crate::typecheck::IntTy::I64),
                                Ty::Int(crate::typecheck::IntTy::I32),
                            ]);
                        }
                        "std::sync::mpsc::unbounded_channel" => {
                            return Ty::Tuple(vec![
                                Ty::Named(
                                    "Sender".to_string(),
                                    vec![Ty::Error],
                                ),
                                Ty::Named(
                                    "Receiver".to_string(),
                                    vec![Ty::Error],
                                ),
                            ]);
                        }
                        "std::sync::mpsc::select" => {
                            return Ty::Tuple(vec![
                                Ty::Int(crate::typecheck::IntTy::I32),
                                Ty::Named(
                                    "Option".to_string(),
                                    vec![Ty::Error],
                                ),
                            ]);
                        }
                        "Some" => {
                            let t = args
                                .first()
                                .map(|a| self.expr_ty(a))
                                .unwrap_or(Ty::Error);
                            return Ty::Named("Option".to_string(), vec![t]);
                        }
                        "Ok" => {
                            let t = args
                                .first()
                                .map(|a| self.expr_ty(a))
                                .unwrap_or(Ty::Error);
                            return Ty::Named("Result".to_string(), vec![t, Ty::Error]);
                        }
                        "Err" => {
                            let t = args
                                .first()
                                .map(|a| self.expr_ty(a))
                                .unwrap_or(Ty::Error);
                            return Ty::Named("Result".to_string(), vec![Ty::Error, t]);
                        }
                        _ => {}
                    }
                    if let Some((enum_name, _)) = name.split_once("::") {
                        if self.info.enums.contains_key(enum_name) {
                            return Ty::Named(enum_name.to_string(), vec![]);
                        }
                    }
                    // v4.11: calling a closure variable.
                    if let Some(id) = self.lookup_var(name) {
                        if let Some(Ty::Fn(_, ret)) =
                            self.vars.get(&id).map(|v| &v.ty)
                        {
                            return (**ret).clone();
                        }
                    }
                    if let Some(sig) = self.info.fns.get(name) {
                        // v4.12.3: `id(&x)` with `fn id<T>(x: T) -> T`
                        // is a `&i64`, not a `T`.
                        if let Some(tps) = self.fn_tparams.get(name) {
                            let mut binds = HashMap::new();
                            for ((_, p), a) in sig.params.iter().zip(args) {
                                bind_tparams(p, &self.expr_ty(a), tps, &mut binds);
                            }
                            return crate::typecheck::subst_ty(&sig.ret, &binds);
                        }
                        return sig.ret.clone();
                    }
                }
                // Phase 5a: `.len()` on an array/String returns i32.
                // Phase 5b: `.push()` on a Vec returns `()`.
                // B0b: the `String` methods' return types.
                // B0c: the `HashMap` methods' return types.
                if let Expr::Field { base, name } = callee.as_ref() {
                    if name == "len" {
                        return Ty::Int(crate::typecheck::IntTy::I32);
                    }
                    if name == "push" || name == "push_str" || name == "insert" {
                        return Ty::Unit;
                    }
                    // v4.10 stdlib batch return types.
                    if name == "capacity" {
                        return Ty::Int(crate::typecheck::IntTy::I32);
                    }
                    if matches!(
                        name.as_str(),
                        "truncate" | "clear" | "reserve" | "push_byte"
                            | "sort_by"
                    ) {
                        return Ty::Unit;
                    }
                    if name == "pop" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Vec(e) => {
                                Ty::Named("Option".to_string(), vec![*e])
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "swap_remove" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Vec(e) => *e,
                            _ => Ty::Error,
                        };
                    }
                    // v1.2: `m.lock()` returns the guard holding the
                    // mutex's protected value; `h.join()` returns
                    // the thread's return value.
                    if name == "lock" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a) if n == "Mutex" && a.len() == 1 => {
                                Ty::Named("MutexGuard".to_string(), vec![a[0].clone()])
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "join" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a)
                                if n == "JoinHandle" && a.len() == 1 =>
                            {
                                a[0].clone()
                            }
                            _ => Ty::Error,
                        };
                    }
                    // v1.3: `tx.send(v)` returns `()`; `rx.recv()`
                    // returns `Option<T>`; `tx.clone()` returns a
                    // second `Sender<T>`. v3.2: `tx.try_send(v)`
                    // returns `bool`; `rx.try_recv()` returns
                    // `Option<T>`.
                    if name == "send" {
                        return Ty::Unit;
                    }
                    if name == "try_send" {
                        return Ty::Bool;
                    }
                    if name == "recv" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a)
                                if n == "Receiver" && a.len() == 1 =>
                            {
                                Ty::Named(
                                    "Option".to_string(),
                                    vec![a[0].clone()],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "try_recv" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a)
                                if n == "Receiver" && a.len() == 1 =>
                            {
                                Ty::Named(
                                    "Option".to_string(),
                                    vec![a[0].clone()],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    // v3.2: `m.try_lock()` returns
                    // `Option<MutexGuard<T>>` (the `lock` shape
                    // above); `m.is_poisoned()` returns `bool`;
                    // the atomic methods return the payload type
                    // (`load`), `()` (`store`) or `bool`
                    // (`compare_exchange`).
                    if name == "try_lock" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a) if n == "Mutex" && a.len() == 1 => {
                                Ty::Named(
                                    "Option".to_string(),
                                    vec![Ty::Named(
                                        "MutexGuard".to_string(),
                                        vec![a[0].clone()],
                                    )],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "is_poisoned" {
                        return Ty::Bool;
                    }
                    if name == "load" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _) if n == "AtomicBool" => Ty::Bool,
                            Ty::Named(n, _) if n == "AtomicI32" => {
                                Ty::Int(crate::typecheck::IntTy::I32)
                            }
                            Ty::Named(n, _) if n == "AtomicUsize" => {
                                Ty::Int(crate::typecheck::IntTy::I64)
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "store" {
                        return Ty::Unit;
                    }
                    if name == "compare_exchange" {
                        return Ty::Bool;
                    }
                    // `std::net` (docs/design/NET.md §1.1): the socket
                    // methods. `accept` / `read_up_to` return
                    // `Result`s (unwrapped by `?` via the
                    // `Expr::Try` arm above); `write_all` /
                    // `write_all_str` return `Result<(), String>`;
                    // `send_to` returns `Result<i32, String>`;
                    // `recv_from` returns
                    // `Result<(Vec<u8>, String), String>`.
                    if name == "accept" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpListener" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![
                                        Ty::Named(
                                            "TcpStream".to_string(),
                                            vec![],
                                        ),
                                        Ty::String,
                                    ],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "read_up_to" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpStream" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![
                                        Ty::Vec(Box::new(Ty::Int(
                                            crate::typecheck::IntTy::U8,
                                        ))),
                                        Ty::String,
                                    ],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "write_all" || name == "write_all_str" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpStream" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![Ty::Unit, Ty::String],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "send_to" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "UdpSocket" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![
                                        Ty::Int(
                                            crate::typecheck::IntTy::I32,
                                        ),
                                        Ty::String,
                                    ],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "recv_from" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "UdpSocket" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![
                                        Ty::Tuple(vec![
                                            Ty::Vec(Box::new(Ty::Int(
                                                crate::typecheck::IntTy::U8,
                                            ))),
                                            Ty::String,
                                        ]),
                                        Ty::String,
                                    ],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    // v4.2 (docs/design/V4.2.md §1.5/§4.1): the
                    // socket extensions. `try_clone` returns the
                    // receiver's own socket type; `local_addr`
                    // returns `Result<String, String>`; the rest
                    // return `Result<(), String>`.
                    if name == "shutdown" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpStream" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![Ty::Unit, Ty::String],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "try_clone" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpListener"
                                    || n == "TcpStream"
                                    || n == "UdpSocket" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![
                                        Ty::Named(n.to_string(), vec![]),
                                        Ty::String,
                                    ],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "set_read_timeout"
                        || name == "set_write_timeout"
                    {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpStream"
                                    || n == "UdpSocket" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![Ty::Unit, Ty::String],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "set_nonblocking" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpListener"
                                    || n == "TcpStream"
                                    || n == "UdpSocket" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![Ty::Unit, Ty::String],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "local_addr" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, _)
                                if n == "TcpListener"
                                    || n == "TcpStream"
                                    || n == "UdpSocket" =>
                            {
                                Ty::Named(
                                    "Result".to_string(),
                                    vec![Ty::String, Ty::String],
                                )
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "clone" {
                        // v1.3: `tx.clone()` returns a second
                        // `Sender<T>`; any other base falls through
                        // to the `String::clone` arm below.
                        if let Ty::Named(n, a) = strip_refs(self.expr_ty(base))
                        {
                            if n == "Sender" && a.len() == 1 {
                                return Ty::Named(
                                    "Sender".to_string(),
                                    vec![a[0].clone()],
                                );
                            }
                        }
                    }
                    if name == "remove" {
                        // v4.10: Vec::remove returns the element;
                        // HashMap::remove returns bool.
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Vec(e) => *e,
                            _ => Ty::Bool,
                        };
                    }
                    if name == "get" {
                        let bt = strip_refs(self.expr_ty(base));
                        return match bt {
                            Ty::Named(n, a)
                                if n == "HashMap" && a.len() == 2 =>
                            {
                                Ty::Named("Option".to_string(), vec![a[1].clone()])
                            }
                            _ => Ty::Error,
                        };
                    }
                    if matches!(
                        name.as_str(),
                        "is_empty" | "starts_with" | "ends_with" | "contains"
                    ) {
                        return Ty::Bool;
                    }
                    if name == "find" {
                        return Ty::Int(crate::typecheck::IntTy::I32);
                    }
                    if matches!(name.as_str(), "trim" | "trim_start" | "trim_end")
                        || name == "to_string"
                        || matches!(name.as_str(), "to_lowercase" | "to_uppercase")
                        || name == "clone"
                    {
                        return Ty::String;
                    }
                    if matches!(
                        name.as_str(),
                        "to_ascii_lowercase" | "to_ascii_uppercase"
                    ) {
                        return Ty::Char;
                    }
                    if name == "split" || name == "lines" || name == "keys" {
                        return Ty::Vec(Box::new(Ty::String));
                    }
                    if name == "entries" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a)
                                if n == "HashMap" && a.len() == 2 =>
                            {
                                Ty::Vec(Box::new(Ty::Tuple(vec![
                                    Ty::String,
                                    a[1].clone(),
                                ])))
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "values" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Named(n, a)
                                if n == "HashMap" && a.len() == 2 =>
                            {
                                Ty::Vec(Box::new(a[1].clone()))
                            }
                            _ => Ty::Error,
                        };
                    }
                    if name == "sort" {
                        return Ty::Unit;
                    }
                    if name == "read_line" || name == "read_bytes" {
                        return Ty::Named(
                            "Result".to_string(),
                            vec![Ty::String, Ty::String],
                        );
                    }
                    if name == "write_line" || name == "flush" {
                        return Ty::Named(
                            "Result".to_string(),
                            vec![Ty::Unit, Ty::String],
                        );
                    }
                    if name == "map" || name == "filter" || name == "collect" {
                        return match strip_refs(self.expr_ty(base)) {
                            Ty::Vec(e) => Ty::Vec(e),
                            _ => Ty::Error,
                        };
                    }
                    if name == "fold" {
                        return args
                            .first()
                            .map(|a| self.expr_ty(a))
                            .unwrap_or(Ty::Error);
                    }
                    // v4.11: calling a struct field that holds
                    // a closure (`s.f(args)`).
                    if let Ty::Fn(_, ret) = self.field_ty(base, name) {
                        return *ret;
                    }
                    // v1.1: a trait method call — its return type,
                    // with `Self` replaced by the receiver type (or
                    // the type parameter, for a bound call on `T`).
                    // Needed so chained trait calls
                    // (`x.doubled().show()`) resolve in the borrow
                    // checker too.
                    if let Some((method, _kind, recv_ast)) =
                        self.resolve_trait_call(base, name)
                    {
                        let (_, ret) = crate::traits::subst_trait_sig(
                            &method, &recv_ast,
                        );
                        return match ret {
                            Some(t) => self.resolve_ast_ty(&t),
                            None => Ty::Unit,
                        };
                    }
                }
                Ty::Error
            }
            Expr::Index { base, index } => match strip_refs(self.expr_ty(base)) {
                // v4.10: string slicing yields an owned String.
                Ty::String | Ty::Str => {
                    if matches!(index.as_ref(), Expr::Range { .. }) {
                        Ty::String
                    } else {
                        Ty::Char
                    }
                }
                Ty::Array(t, _) | Ty::Slice(t) | Ty::Vec(t) => {
                    // Phase 5b: `v[a..b]` is a slice of the elements.
                    if matches!(index.as_ref(), Expr::Range { .. }) {
                        Ty::Slice(t)
                    } else {
                        *t
                    }
                }
                _ => Ty::Error,
            },
            Expr::Struct { name, .. } => Ty::Named(name.clone(), vec![]),
            Expr::Field { base, name } => self.field_ty(base, name),
            Expr::If {
                then_branch,
                else_branch,
                ..
            } => match self.block_tail_ty(then_branch) {
                Some(t) => t,
                None => match else_branch {
                    Some(e) => self.expr_ty(e),
                    None => Ty::Unit,
                },
            },
            Expr::Block(stmts) | Expr::UnsafeBlock(stmts) => {
                self.block_tail_ty(stmts).unwrap_or(Ty::Unit)
            }
            Expr::RawAddr { mutable, place } => Ty::RawPtr {
                mutable: *mutable,
                inner: Box::new(self.expr_ty(place)),
            },
            Expr::Asm { .. } => Ty::Unit,
            Expr::Loop(_) | Expr::While { .. } | Expr::For { .. } => Ty::Unit,
            Expr::Match { arms, .. } => arms
                .first()
                .map(|a| self.expr_ty(&a.body))
                .unwrap_or(Ty::Error),
            Expr::Range { start, .. } => Ty::Range(Box::new(self.expr_ty(start))),
            Expr::Cast { ty, .. } => self.resolve_ast_ty(ty),
            Expr::Try(expr) => match self.expr_ty(expr) {
                Ty::Named(n, args) if n == "Option" && args.len() == 1 => args[0].clone(),
                Ty::Named(n, args) if n == "Result" && args.len() == 2 => args[0].clone(),
                _ => Ty::Error,
            },
            // v4.0: `.await` unwraps a `Future<T>` to its `T`.
            Expr::Await(expr) => match self.expr_ty(expr) {
                Ty::Named(n, args) if n == "Future" && args.len() == 1 => args[0].clone(),
                _ => Ty::Error,
            },
            // v4.11: a closure literal's type, from the type
            // checker's record (only Copy-vs-Move matters here:
            // a closure value is always Move).
            Expr::Closure { id, .. } => match self
                .info
                .check_info
                .closures
                .iter()
                .find(|c| c.id == *id)
            {
                Some(info) => Ty::Fn(
                    info.params
                        .iter()
                        .map(|(_, t, _)| self.resolve_ast_ty(t))
                        .collect(),
                    Box::new(self.resolve_ast_ty(&info.ret)),
                ),
                None => Ty::Fn(vec![], Box::new(Ty::Error)),
            },
        }
    }

    /// Resolve a trait method call on `base` (v1.1): the trait
    /// method, its self kind, and the receiver type in AST form.
    /// Returns `None` when the call is not a trait call at all (an
    /// inherent method, a builtin, or a receiver the resolver cannot
    /// type) — the caller then falls through to its usual
    /// treatment — and on ambiguity, which the type checker has
    /// already rejected before the borrow checker runs.
    fn resolve_trait_call(
        &self,
        base: &Expr,
        name: &str,
    ) -> Option<(TraitMethod, SelfKind, Type)> {
        let bt = self.expr_ty(base);
        if bt == Ty::Error {
            return None;
        }
        let recv_ty = match &bt {
            Ty::Ref { inner, .. } => (**inner).clone(),
            _ => bt.clone(),
        };
        let recv_ast = crate::traits::ty_to_ast(&recv_ty)?;
        let resolved = match &recv_ty {
            Ty::Named(t, a)
                if a.is_empty() && self.cur_type_params.contains(t) =>
            {
                let bounds = self
                    .cur_bounds
                    .get(t)
                    .cloned()
                    .unwrap_or_default();
                crate::traits::resolve_trait_method_for_param(
                    &self.traits, name, &bounds,
                )
                .ok()?
            }
            _ => crate::traits::resolve_trait_method(
                &self.traits,
                &self.prog.trait_impls,
                name,
                &recv_ast,
            )
            .ok()?,
        };
        let (_trait_name, method) = resolved?;
        let kind = crate::traits::trait_self_kind(&method)?;
        Some((method, kind, recv_ast))
    }

    /// Resolve an AST type to a resolved type, using the type checker's
    /// struct/enum tables. Only needed for `as` casts.
    fn resolve_ast_ty(&self, t: &Type) -> Ty {
        match t {
            Type::Unit => Ty::Unit,
            Type::Ref { mutable, inner } => Ty::Ref {
                mutable: *mutable,
                inner: Box::new(self.resolve_ast_ty(inner)),
            },
            Type::RawPtr { mutable, inner } => Ty::RawPtr {
                mutable: *mutable,
                inner: Box::new(self.resolve_ast_ty(inner)),
            },
            Type::Array { inner, size } => {
                Ty::Array(Box::new(self.resolve_ast_ty(inner)), *size)
            }
            Type::Slice(inner) => Ty::Slice(Box::new(self.resolve_ast_ty(inner))),
            Type::Tuple(tys) => {
                Ty::Tuple(tys.iter().map(|t| self.resolve_ast_ty(t)).collect())
            }
            Type::Named(name, args) => {
                if let Some(it) = crate::typecheck::IntTy::from_name(name) {
                    return Ty::Int(it);
                }
                if let Some(ft) = crate::typecheck::FloatTy::from_name(name) {
                    return Ty::Float(ft);
                }
                match name.as_str() {
                    "bool" => Ty::Bool,
                    "char" => Ty::Char,
                    "str" => Ty::Str,
                    "String" => Ty::String,
                    "Vec" if args.len() == 1 => {
                        Ty::Vec(Box::new(self.resolve_ast_ty(&args[0])))
                    }
                    "Box" if args.len() == 1 => {
                        Ty::Box(Box::new(self.resolve_ast_ty(&args[0])))
                    }
                    "Option" if args.len() == 1 => Ty::Named(
                        "Option".to_string(),
                        vec![self.resolve_ast_ty(&args[0])],
                    ),
                    "Result" if args.len() == 2 => Ty::Named(
                        "Result".to_string(),
                        vec![self.resolve_ast_ty(&args[0]), self.resolve_ast_ty(&args[1])],
                    ),
                    // B0c (G-10): `HashMap<String, V>` (only used
                    // for `as` casts, like the other arms here).
                    "HashMap" if args.len() == 2 => Ty::Named(
                        "HashMap".to_string(),
                        vec![Ty::String, self.resolve_ast_ty(&args[1])],
                    ),
                    _ => {
                        // v1.1: a type parameter of the function
                        // being checked is its own type (so the
                        // return type of a trait call on a `T`
                        // receiver round-trips).
                        if args.is_empty()
                            && self.cur_type_params.contains(name)
                        {
                            return Ty::Named(name.clone(), vec![]);
                        }
                        if self.info.structs.contains_key(name)
                            || self.info.enums.contains_key(name)
                        {
                            Ty::Named(name.clone(), vec![])
                        } else {
                            Ty::Error
                        }
                    }
                }
            }
            // v4.0: `dyn Trait` / `impl Trait` never appear in an
            // `as` cast; the borrow checker has nothing to resolve
            // here (the type checker has already validated them).
            Type::Dyn(_) | Type::ImplTrait(_) => Ty::Error,
            // v4.11: closure/function value type.
            Type::Fn { params, ret } => Ty::Fn(
                params.iter().map(|t| self.resolve_ast_ty(t)).collect(),
                Box::new(self.resolve_ast_ty(ret)),
            ),
        }
    }

    /// Type of a block's tail value, if it has one.
    fn block_tail_ty(&self, stmts: &[Stmt]) -> Option<Ty> {
        match stmts.last() {
            Some(Stmt::Expr(e, false, _)) => Some(self.expr_ty(e)),
            _ => None,
        }
    }

    /// A bare unit variant name (e.g. `Red` for `enum Color { Red }`)
    /// that unambiguously names one variant — mirroring the type
    /// checker's `bare_unit_variant`. Used to tell a variant pattern
    /// from a binding pattern.
    fn bare_unit_variant(&self, name: &str) -> Option<String> {
        let mut found: Option<String> = None;
        for (enum_name, variants) in &self.info.enums {
            for (vname, fields) in variants {
                if vname == name && fields.is_empty() {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(enum_name.clone());
                }
            }
        }
        found
    }

    // ---------- places ----------

    /// Resolve a place expression to the variable(s) it may refer to.
    /// Pure: reads `vars`/`scopes` only, changes no state. A deref of a
    /// variable follows that variable's recorded borrow origins; a deref
    /// of anything else tracks the place holding the reference (its
    /// ultimate referent is untracked — see the header note).
    fn resolve_place(&self, e: &Expr) -> PlaceRes {
        match e {
            Expr::Ident(name) => match self.lookup_var(name) {
                Some(id) => PlaceRes {
                    roots: vec![(id, vec![])],
                    intermediates: vec![],
                },
                None => PlaceRes::default(), // a const: not a trackable place
            },
            Expr::Field { base, name } => {
                let mut res = self.resolve_place(base);
                for (_, path) in &mut res.roots {
                    path.push(PathElem::Field(name.clone()));
                }
                res
            }
            Expr::Index { base, .. } => {
                let mut res = self.resolve_place(base);
                for (_, path) in &mut res.roots {
                    path.push(PathElem::Index);
                }
                res
            }
            Expr::Unary {
                op: UnOp::Deref,
                expr,
            } => match expr.as_ref() {
                Expr::Ident(name) => match self.lookup_var(name) {
                    Some(id) => {
                        let mut res = PlaceRes::default();
                        // Reborrowing through a `&mut` freezes the
                        // original reference (verified against rustc);
                        // through a shared `&` it does not.
                        let freezes = matches!(
                            self.vars.get(&id).map(|v| &v.ty),
                            Some(Ty::Ref {
                                mutable: true,
                                ..
                            })
                        );
                        if freezes {
                            res.intermediates.push(id);
                        }
                        let origins = self
                            .vars
                            .get(&id)
                            .map(|v| v.borrow_of.clone())
                            .unwrap_or_default();
                        let locals: Vec<(VarId, Vec<PathElem>)> = origins
                            .iter()
                            .filter_map(|o| match o {
                                Origin::Local(root, path) => {
                                    Some((*root, path.clone()))
                                }
                                _ => None,
                            })
                            .collect();
                        if locals.is_empty() {
                            // The referent is not a tracked local (a
                            // constant, an unknown origin, or a
                            // parameter's referent): track the reference
                            // variable itself.
                            res.roots.push((id, vec![PathElem::Deref]));
                        } else {
                            res.roots = locals;
                        }
                        res
                    }
                    None => PlaceRes::default(),
                },
                _ => {
                    // `*(<place>)`: the referent is untracked, but the
                    // place holding the reference is.
                    let mut res = self.resolve_place(expr);
                    for (_, path) in &mut res.roots {
                        path.push(PathElem::Deref);
                    }
                    res
                }
            },
            _ => PlaceRes::default(),
        }
    }

    /// Walk the value sub-expressions of a place (array indices) and
    /// record a use of the place's root variable (Analyze pass). In the
    /// Check pass this only walks index expressions; the root itself is
    /// checked by the caller from the `PlaceRes`.
    fn walk_place_parts(&mut self, e: &Expr) -> Result<(), BorrowError> {
        match e {
            Expr::Ident(name) => {
                if let Some(id) = self.lookup_var(name) {
                    self.record_use(id);
                }
                Ok(())
            }
            Expr::Field { base, .. } => self.walk_place_parts(base),
            Expr::Index { base, index } => {
                self.walk_place_parts(base)?;
                self.check_expr(index, Ctx::Read, Dest::Transient)
            }
            Expr::Unary {
                op: UnOp::Deref,
                expr,
            } => match expr.as_ref() {
                Expr::Ident(name) => {
                    if let Some(id) = self.lookup_var(name) {
                        self.record_use(id);
                    }
                    Ok(())
                }
                _ => self.check_expr(expr, Ctx::Read, Dest::Transient),
            },
            _ => self.check_expr(e, Ctx::Read, Dest::Transient),
        }
    }

    fn format_place(&self, root: VarId, path: &[PathElem]) -> String {
        let mut s = self
            .vars
            .get(&root)
            .map(|v| v.name.clone())
            .unwrap_or_default();
        for elem in path {
            match elem {
                PathElem::Field(n) => {
                    s.push('.');
                    s.push_str(n);
                }
                PathElem::Index => s.push_str("[_]"),
                PathElem::Deref => {
                    s = format!("*({s})");
                }
            }
        }
        s
    }

    // ---------- loans ----------

    /// Check a use of a place's roots: the root must not have been moved,
    /// and no conflicting loan may be live. A read is blocked only by a
    /// mutable loan; a move or a write is blocked by any loan.
    fn check_place_roots(
        &self,
        roots: &[(VarId, Vec<PathElem>)],
        kind: UseKind,
    ) -> Result<(), BorrowError> {
        for (root, path) in roots {
            let Some(state) = self.vars.get(root) else {
                continue;
            };
            if state.moved {
                return self.err(format!(
                    "use of moved value `{}` (moved at line {})",
                    state.name, state.moved_line
                ));
            }
            for loan in &self.loans {
                if loan.root == *root && paths_overlap(&loan.path, path) {
                    let place = self.format_place(*root, path);
                    match kind {
                        UseKind::Read if loan.mutable => {
                            return self.err(format!(
                                "cannot use `{place}` because it is mutably borrowed"
                            ));
                        }
                        UseKind::Move => {
                            return self.err(format!(
                                "cannot move out of `{place}` because it is borrowed"
                            ));
                        }
                        UseKind::Write => {
                            return self.err(format!(
                                "cannot assign to `{place}` because it is borrowed"
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }

    /// Check the intermediate variables of a place (variables
    /// dereferenced on the way to it): each is read, so it must not have
    /// been moved and must not be mutably borrowed.
    fn check_place_intermediates(&self, res: &PlaceRes) -> Result<(), BorrowError> {
        for id in &res.intermediates {
            let Some(state) = self.vars.get(id) else {
                continue;
            };
            if state.moved {
                return self.err(format!(
                    "use of moved value `{}` (moved at line {})",
                    state.name, state.moved_line
                ));
            }
            for loan in &self.loans {
                if loan.root == *id && loan.mutable && paths_overlap(&loan.path, &[]) {
                    return self.err(format!(
                        "cannot use `{}` because it is mutably borrowed",
                        state.name
                    ));
                }
            }
        }
        Ok(())
    }

    /// Borrowers whose loans are shadowed by a reborrow through
    /// `intermediates`: the intermediates themselves, plus (transitively)
    /// any variable whose loan was itself created by reborrowing through
    /// a shadowed variable. A shadowed loan does not conflict with the
    /// new borrow — the new borrow is derived from it.
    fn shadowed_borrowers(&self, intermediates: &[VarId]) -> HashSet<VarId> {
        let mut set: HashSet<VarId> = intermediates.iter().copied().collect();
        loop {
            let mut changed = false;
            for loan in &self.loans {
                if let Some(v) = loan.derived_from {
                    if set.contains(&loan.borrower_as_var().unwrap_or(u32::MAX))
                        && !set.contains(&v)
                    {
                        // The loan's borrower is shadowed, and the loan
                        // was created by reborrowing through `v`: `v`
                        // is shadowed too.
                        set.insert(v);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        set
    }

    /// Create the loan(s) for `&place` / `&mut place`, after the caller
    /// has checked that the place itself may be borrowed. `dest` is who
    /// holds the new borrow. Also creates "freeze" loans on the
    /// intermediate variables (reborrowing through a `&mut` freezes it)
    /// and propagates freezes held by those intermediates, so a reborrow
    /// chain keeps the whole chain frozen.
    fn create_borrow(
        &mut self,
        res: &PlaceRes,
        mutable: bool,
        dest: Dest,
        line: usize,
    ) -> Result<(), BorrowError> {
        // Conflict check, ignoring loans shadowed by this reborrow.
        let shadowed = self.shadowed_borrowers(&res.intermediates);
        for (root, path) in &res.roots {
            for loan in &self.loans {
                if loan.root != *root || !paths_overlap(&loan.path, path) {
                    continue;
                }
                if let Some(b) = loan.borrower_as_var() {
                    if shadowed.contains(&b) {
                        continue;
                    }
                }
                let name = self
                    .vars
                    .get(root)
                    .map(|v| v.name.clone())
                    .unwrap_or_default();
                if mutable {
                    if loan.mutable {
                        return self.err(format!(
                            "cannot borrow `{name}` as mutable more than once at a time (first borrowed at line {})",
                            loan.line
                        ));
                    }
                    return self.err(format!(
                        "cannot borrow `{name}` as mutable because it is also borrowed as immutable (borrowed at line {})",
                        loan.line
                    ));
                } else if loan.mutable {
                    return self.err(format!(
                        "cannot borrow `{name}` as immutable because it is also borrowed as mutable (borrowed at line {})",
                        loan.line
                    ));
                }
            }
        }
        // Liveness rule: the borrowed place must outlive the holder.
        let borrower = match dest {
            Dest::Var(v) => Borrower::Var(v),
            Dest::Transient => Borrower::Transient,
            Dest::Escaped => Borrower::Escaped,
        };
        if let Dest::Var(d) = dest {
            let ddepth = self.vars.get(&d).map(|v| v.depth).unwrap_or(0);
            for (root, _) in &res.roots {
                if let Some(rstate) = self.vars.get(root) {
                    if rstate.depth > ddepth {
                        return self.err(format!(
                            "borrowed value `{}` does not live long enough",
                            rstate.name
                        ));
                    }
                }
            }
        } else if dest == Dest::Transient {
            for (root, _) in &res.roots {
                if let Some(rstate) = self.vars.get(root) {
                    if rstate.depth > self.stmt_depth {
                        return self.err(format!(
                            "borrowed value `{}` does not live long enough",
                            rstate.name
                        ));
                    }
                }
            }
        }
        let derived_from = res.intermediates.first().copied();
        let born = self.next_loan;
        self.next_loan += 1;
        for (root, path) in &res.roots {
            self.loans.push(Loan {
                root: *root,
                path: path.clone(),
                mutable,
                borrower,
                derived_from,
                freeze: false,
                line,
                born,
            });
        }
        // Freeze the intermediates, and propagate any freeze they hold.
        let mut extra_freezes: Vec<Loan> = Vec::new();
        for id in &res.intermediates {
            extra_freezes.push(Loan {
                root: *id,
                path: vec![],
                mutable: false,
                borrower,
                derived_from: Some(*id),
                freeze: true,
                line,
                born,
            });
            for loan in &self.loans {
                if loan.freeze && loan.borrower_as_var() == Some(*id) {
                    extra_freezes.push(Loan {
                        root: loan.root,
                        path: loan.path.clone(),
                        mutable: false,
                        borrower,
                        derived_from: Some(*id),
                        freeze: true,
                        line,
                        born,
                    });
                }
            }
        }
        // v4.12.3: a borrow of a value that holds references gives access
        // to them: the new holder keeps their borrows alive too.
        for (root, _) in &res.roots {
            for loan in &self.loans {
                if !loan.freeze
                    && loan.born != born
                    && loan.borrower_as_var() == Some(*root)
                    && borrower != Borrower::Var(*root)
                {
                    let mut l = loan.clone();
                    l.borrower = borrower;
                    l.born = born;
                    extra_freezes.push(l);
                }
            }
        }
        self.loans.extend(extra_freezes);
        Ok(())
    }

    /// A variable holding a reference was moved/copied into `dest`:
    /// move its loans to the destination (for a `&mut`, which is `Move`)
    /// or duplicate them there (for a `&T`, which is `Copy` and stays
    /// live in the source too).
    fn transfer_loans(&mut self, from: VarId, dest: Dest, copy: bool) {
        let borrower = match dest {
            Dest::Var(v) => Borrower::Var(v),
            Dest::Transient => Borrower::Transient,
            Dest::Escaped => Borrower::Escaped,
        };
        let born = self.next_loan;
        self.next_loan += 1;
        let mut dupes: Vec<Loan> = Vec::new();
        for loan in self.loans.iter().chain(self.replaced.iter()) {
            if loan.borrower_as_var() == Some(from) {
                let mut l = loan.clone();
                l.borrower = borrower;
                l.born = born;
                dupes.push(l);
            }
        }
        if !copy {
            self.kill_loans_of(from);
        }
        self.loans.extend(dupes);
    }

    /// v4.12.3: the value just checked was built from the values whose
    /// borrows were created since `mark` (call arguments, say), and it
    /// may hold any of them: `dest` holds them too.
    fn adopt(&mut self, mark: usize, dest: Dest) {
        let borrower = match dest {
            Dest::Var(v) => Borrower::Var(v),
            Dest::Transient => return,
            Dest::Escaped => Borrower::Escaped,
        };
        let taken: Vec<Loan> = self
            .loans
            .iter()
            .filter(|l| {
                l.born >= mark && matches!(l.borrower, Borrower::Transient)
            })
            .cloned()
            .collect();
        for mut l in taken {
            if l.root == loan_holder(borrower) {
                continue;
            }
            l.borrower = borrower;
            if !self.loans.iter().any(|o| o.same(&l)) {
                self.loans.push(l);
            }
        }
    }

    /// v4.12.3: the bindings of the innermost scope hold parts of a
    /// matched value: they hold its borrows.
    fn lend_to_bindings(&mut self, from: Option<VarId>, scrut: &[Loan]) {
        let mut ids: Vec<VarId> = self
            .scopes
            .last()
            .map(|s| s.values().copied().collect())
            .unwrap_or_default();
        ids.sort();
        for id in ids {
            if !self.vars.get(&id).map_or(false, |v| self.carries_borrow(&v.ty)) {
                continue;
            }
            if let Some(f) = from {
                self.transfer_loans(f, Dest::Var(id), true);
            }
            for l in scrut {
                let mut l = l.clone();
                l.borrower = Borrower::Var(id);
                self.loans.push(l);
            }
        }
    }

    /// v4.12.3: the variable a place expression starts from, whatever is
    /// dereferenced on the way; a method such as `v.pop()` takes its
    /// result out of the receiver.
    fn base_var(&self, e: &Expr) -> Option<VarId> {
        match e {
            Expr::Ident(name) => self.lookup_var(name),
            Expr::Field { base, .. } | Expr::Index { base, .. } => {
                self.base_var(base)
            }
            Expr::Unary {
                op: UnOp::Deref | UnOp::Ref | UnOp::RefMut,
                expr,
            } => self.base_var(expr),
            Expr::Call { callee, .. } => match callee.as_ref() {
                Expr::Field { base, .. } => self.base_var(base),
                _ => None,
            },
            _ => None,
        }
    }

    /// v4.12.3: values with these `origins`, whose borrows were created
    /// since `mark`, are stored somewhere reachable from the variable
    /// `first` or from the places `into`. Whoever may own that slot now
    /// holds the borrows: `first` itself and, through a `&mut`, the
    /// variables it points into. Behind a reference parameter the slot
    /// belongs to the caller, so the borrow never ends.
    fn store_into(
        &mut self,
        first: Option<VarId>,
        into: &[Origin],
        mark: usize,
        origins: &[Origin],
    ) -> Result<(), BorrowError> {
        let mut holders: Vec<VarId> = first.into_iter().collect();
        for o in into {
            if let Origin::Local(r, _) = o {
                if !holders.contains(r) {
                    holders.push(*r);
                }
            }
        }
        let mut i = 0;
        while i < holders.len() {
            if let Some(v) = self.vars.get(&holders[i]) {
                if contains_mut_ref(&v.ty) {
                    for o in &v.borrow_of {
                        if let Origin::Local(r, _) = o {
                            if !holders.contains(r) {
                                holders.push(*r);
                            }
                        }
                    }
                }
            }
            i += 1;
        }
        let stored: Vec<Loan> = self
            .loans
            .iter()
            .filter(|l| {
                l.born >= mark
                    && !l.borrower_as_var().map_or(false, |b| !holders.contains(&b))
            })
            .cloned()
            .collect();
        for h in holders {
            let Some(state) = self.vars.get(&h) else {
                continue;
            };
            if !contains_ref(&state.ty) {
                continue;
            }
            let depth = state.depth;
            let outside = depth == 1 && contains_mut_ref(&state.ty);
            self.check_origins_store(origins, depth)?;
            if outside {
                for o in origins {
                    if let Origin::Local(r, p) = o {
                        if self.owned_by_fn(*r, p) {
                            let name = self
                                .vars
                                .get(r)
                                .map(|v| v.name.clone())
                                .unwrap_or_default();
                            return self.err(format!(
                                "borrowed value `{name}` does not live long enough"
                            ));
                        }
                    }
                }
            }
            if let Some(state) = self.vars.get_mut(&h) {
                for o in origins {
                    if !state.borrow_of.contains(o)
                        && !matches!(o, Origin::Local(r, _) if *r == h)
                    {
                        state.borrow_of.push(o.clone());
                    }
                }
            }
            let borrower = if outside {
                Borrower::Escaped
            } else {
                Borrower::Var(h)
            };
            for l in &stored {
                if l.root == h {
                    continue;
                }
                let mut l = l.clone();
                l.borrower = borrower;
                if !self.loans.iter().any(|o| o.same(&l)) {
                    self.loans.push(l);
                }
            }
        }
        Ok(())
    }

    /// v4.12.3: storage the function itself owns: a local, or a parameter
    /// passed by value (its own slot, not what it refers to).
    fn owned_by_fn(&self, root: VarId, path: &[PathElem]) -> bool {
        match self.vars.get(&root) {
            Some(v) => {
                v.depth > 1
                    || !(matches!(v.ty, Ty::Ref { .. } | Ty::RawPtr { .. })
                        || matches!(path.first(), Some(PathElem::Deref))
                            && contains_ref(&v.ty))
            }
            None => false,
        }
    }

    /// v4.12.3: a call with a `&mut` argument that can reach references
    /// may store any other argument there: `put(&mut v, &x)`.
    fn store_args(
        &mut self,
        args: &[&Expr],
        mark: usize,
    ) -> Result<(), BorrowError> {
        if self.mode != Mode::Check || args.len() < 2 {
            return Ok(());
        }
        let tys: Vec<Ty> = args.iter().map(|a| self.expr_ty(a)).collect();
        for i in 0..args.len() {
            let Ty::Ref { mutable: true, inner } = &tys[i] else {
                continue;
            };
            if !contains_ref(inner) {
                continue;
            }
            let mut origins: Vec<Origin> = Vec::new();
            let mut any = false;
            for j in 0..args.len() {
                if j != i && contains_ref(&tys[j]) {
                    any = true;
                    for o in self.expr_borrow_of(args[j]) {
                        if !origins.contains(&o) {
                            origins.push(o);
                        }
                    }
                }
            }
            if any {
                let into = self.expr_borrow_of(args[i]);
                self.store_into(self.base_var(args[i]), &into, mark, &origins)?;
            }
        }
        Ok(())
    }

    /// Drop every loan held by `var` (its old value is replaced).
    fn kill_loans_of(&mut self, var: VarId) {
        self.loans
            .retain(|l| l.borrower_as_var() != Some(var));
    }

    // ---------- origin analysis ----------

    /// Origins of the reference(s) a value expression may hold. Empty
    /// means "holds no reference to a local" (a plain value, or a
    /// reference to a constant). `Origin::Unknown` is listed explicitly
    /// when the origin cannot be determined.
    fn expr_borrow_of(&self, e: &Expr) -> Vec<Origin> {
        match e {
            Expr::Int(_)
            | Expr::Float(_)
            | Expr::Str(_)
            | Expr::Char(_)
            | Expr::Bool(_) => vec![],
            Expr::Ident(name) => match self.lookup_var(name) {
                Some(id) => match self.vars.get(&id) {
                    Some(v) if self.holds_no_borrow(&v.ty) => vec![],
                    Some(v) => v.borrow_of.clone(),
                    None => vec![Origin::Unknown],
                },
                None => vec![], // a const: borrows nothing local
            },
            Expr::Tuple(elems) | Expr::Array(elems) => {
                union_origins(elems.iter().map(|e| self.expr_borrow_of(e)))
            }
            Expr::Unary { op, expr } => match op {
                UnOp::Ref | UnOp::RefMut => {
                    // v4.10: `&s[a..b]` is an owned String copy,
                    // not a borrow of `s`.
                    if let Expr::Index { base, index } = expr.as_ref() {
                        if matches!(index.as_ref(), Expr::Range { .. })
                            && matches!(
                                strip_refs(self.expr_ty(base)),
                                Ty::String | Ty::Str
                            )
                        {
                            return vec![];
                        }
                    }
                    let res = self.resolve_place(expr);
                    if res.roots.is_empty() {
                        if is_literal_expr(expr) {
                            vec![]
                        } else if is_place_shaped(expr) {
                            // A place that does not resolve (yet): the
                            // variable is declared inside the value
                            // being inspected (e.g. a block tail `&x`)
                            // and has not been walked yet, or it is a
                            // const. Its origin is unknown here; the
                            // real check runs when the value is walked.
                            vec![Origin::Unknown]
                        } else {
                            vec![Origin::Temp]
                        }
                    } else {
                        res.roots
                            .into_iter()
                            .map(|(r, p)| Origin::Local(r, p))
                            .collect()
                    }
                }
                UnOp::Deref => {
                    if matches!(self.expr_ty(expr), Ty::Ref { .. }) {
                        // A reference obtained by dereferencing: its
                        // origin is untracked (`&&T`).
                        vec![Origin::Unknown]
                    } else {
                        vec![]
                    }
                }
                UnOp::Neg | UnOp::Not => vec![],
            },
            Expr::Binary { .. } | Expr::Range { .. } | Expr::Cast { .. } => vec![],
            Expr::Call { callee, args } => {
                if let Expr::Ident(name) = callee.as_ref() {
                    match name.as_str() {
                        "println!" | "print!" | "panic!" | "String::from"
                        | "format!" | "assert!" | "assert_eq!"
                        | "std::process::run_capture" => {
                            return vec![];
                        }
                        "std::env::args"
                        | "std::fs::read_to_string"
                        | "std::fs::write"
                        | "std::fs::write_bytes"
                        | "std::fs::append"
                        | "std::fs::append_bytes"
                        | "std::time::unix_now"
                        | "std::time::unix_now_parts"
                        | "std::time::unix_now_millis"
                        | "std::time::monotonic_nanos"
                        | "std::time::elapsed_nanos"
                        | "std::time::elapsed_millis"
                        | "std::fs::set_executable"
                        | "std::fs::create_dir_all"
                        | "std::fs::remove_file"
                        | "std::fs::remove_dir"
                        | "std::fs::read_dir"
                        | "std::env::current_dir"
                        | "std::io::read_stdin_line"
                        | "std::io::read_stdin_bytes"
                        | "std::io::read_fd"
                        | "std::io::write_fd"
                        | "std::io::close_fd"
                        | "__ferra_io_open"
                        | "std::process::spawn"
                        | "std::process::spawn_pipe"
                        | "std::process::wait"
                        | "std::process::id"
                        | "std::process::exit" => {
                            // B0b: these return owned values (or
                            // `()`) that borrow from nothing local;
                            // their arguments are only read.
                            return vec![];
                        }
                        // v1.2: a `Mutex` / `JoinHandle` borrows from
                        // nothing local — the mutex box and the handle
                        // box are heap values, and the spawn argument
                        // is moved into the thread.
                        "Mutex::new" | "std::thread::spawn" => {
                            return vec![];
                        }
                        "vec!" => {
                            return union_origins(
                                args.iter().map(|a| self.expr_borrow_of(a)),
                            );
                        }
                        "Some" | "Ok" | "Err" => {
                            return union_origins(
                                args.iter().map(|a| self.expr_borrow_of(a)),
                            );
                        }
                        _ => {}
                    }
                    if name.contains("::") {
                        return union_origins(
                            args.iter().map(|a| self.expr_borrow_of(a)),
                        );
                    }
                }
                // A call returning a reference is assumed to borrow from
                // its reference-typed arguments; with no such argument
                // it borrows a constant.
                let ret = self.expr_ty(e);
                if !contains_ref(&ret) {
                    return vec![];
                }
                let mut origins: Vec<Origin> = Vec::new();
                let mut saw_ref_arg = false;
                if let Some(recv) = self.receiver_borrow(callee) {
                    saw_ref_arg = true;
                    origins = self.expr_borrow_of(&recv);
                }
                for arg in args {
                    if contains_ref(&self.expr_ty(arg)) {
                        saw_ref_arg = true;
                        for o in self.expr_borrow_of(arg) {
                            if !origins.contains(&o) {
                                origins.push(o);
                            }
                        }
                    }
                }
                if !saw_ref_arg {
                    vec![]
                } else {
                    origins
                }
            }
            Expr::Index { base, .. } | Expr::Field { base, .. } => {
                let origins = self.expr_borrow_of(base);
                // v4.12.3: a number read out of `*v` does not borrow `v`.
                if !origins.is_empty() && self.holds_no_borrow(&self.expr_ty(e)) {
                    return vec![];
                }
                origins
            }
            Expr::Struct { fields, .. } => union_origins(
                fields.iter().map(|(_, v)| self.expr_borrow_of(v)),
            ),
            Expr::If {
                then_branch,
                else_branch,
                ..
            } => {
                let mut origins = match self.block_tail_origins(then_branch) {
                    Some(o) => o,
                    None => vec![],
                };
                if let Some(e) = else_branch {
                    for o in self.expr_borrow_of(e) {
                        if !origins.contains(&o) {
                            origins.push(o);
                        }
                    }
                }
                origins
            }
            Expr::Block(stmts) | Expr::UnsafeBlock(stmts) => {
                self.block_tail_origins(stmts).unwrap_or_default()
            }
            Expr::RawAddr { .. } => vec![],
            Expr::Asm { operands, .. } => union_origins(operands.iter().map(|o| match o {
                AsmOperand::In { expr, .. } => self.expr_borrow_of(expr),
                AsmOperand::InOut { place, .. } => self.expr_borrow_of(place),
                _ => vec![],
            })),
            Expr::Loop(_) | Expr::While { .. } | Expr::For { .. } => vec![],
            Expr::Match { arms, .. } => union_origins(
                arms.iter().map(|a| self.expr_borrow_of(&a.body)),
            ),
            Expr::Try(expr) => self.expr_borrow_of(expr),
            Expr::Await(expr) => self.expr_borrow_of(expr),
            // v4.11: a closure value borrows nothing (captures
            // are owned by its environment).
            Expr::Closure { .. } => vec![],
        }
    }

    /// v4.12.3: what a method's result may borrow from its receiver:
    /// `&recv` for `&self` / `&mut self`, the receiver itself when it is
    /// passed (or, for `v.pop()`, emptied) by value.
    fn receiver_borrow(&self, callee: &Expr) -> Option<Expr> {
        let Expr::Field { base, name } = callee else {
            return None;
        };
        match self.resolve_trait_call(base, name) {
            Some((_, kind, _)) if kind != SelfKind::ByValue => {
                Some(Expr::Unary {
                    op: UnOp::Ref,
                    expr: Box::new(self.receiver_place(base)),
                })
            }
            _ if contains_ref(&self.expr_ty(base)) => Some((**base).clone()),
            _ => None,
        }
    }

    /// Origins of a block's tail value, if it has one.
    fn block_tail_origins(&self, stmts: &[Stmt]) -> Option<Vec<Origin>> {
        match stmts.last() {
            Some(Stmt::Expr(e, false, _)) => Some(self.expr_borrow_of(e)),
            _ => None,
        }
    }

    /// A value with these origins is stored into a variable at
    /// `dest_depth`: every borrowed place must outlive that variable,
    /// and no temporary may be stored at all.
    fn check_origins_store(
        &self,
        origins: &[Origin],
        dest_depth: usize,
    ) -> Result<(), BorrowError> {
        for o in origins {
            match o {
                Origin::Temp => {
                    return self.err(
                        "cannot store a reference to a temporary value; \
                         the temporary is dropped at the end of this statement"
                            .to_string(),
                    );
                }
                Origin::Local(root, _) => {
                    if let Some(state) = self.vars.get(root) {
                        if state.depth > dest_depth {
                            return self.err(format!(
                                "borrowed value `{}` does not live long enough",
                                state.name
                            ));
                        }
                    }
                }
                Origin::Unknown => {}
            }
        }
        Ok(())
    }

    // ---------- escaping values ----------

    /// Check that no borrow inside a value that escapes (a `return`, or
    /// a block tail flowing into a transient position) dangles: every
    /// borrowed place must be declared at depth `<= max_depth` (for a
    /// return that means a parameter, depth 1).
    fn check_escaped_value(
        &self,
        e: &Expr,
        max_depth: usize,
        ctx: EscapeCtx,
    ) -> Result<(), BorrowError> {
        if self.mode != Mode::Check {
            return Ok(());
        }
        match e {
            Expr::Int(_)
            | Expr::Float(_)
            | Expr::Str(_)
            | Expr::Char(_)
            | Expr::Bool(_)
            | Expr::Binary { .. }
            | Expr::Range { .. }
            | Expr::Cast { .. }
            | Expr::Loop(_)
            | Expr::While { .. }
            | Expr::For { .. } => Ok(()),
            Expr::Ident(name) => {
                if let Some(id) = self.lookup_var(name) {
                    let origins = self
                        .vars
                        .get(&id)
                        .map(|v| v.borrow_of.clone())
                        .unwrap_or_default();
                    self.check_origins_escape(&origins, max_depth, ctx)
                } else {
                    Ok(())
                }
            }
            Expr::Tuple(elems) | Expr::Array(elems) => {
                for elem in elems {
                    self.check_escaped_value(elem, max_depth, ctx)?;
                }
                Ok(())
            }
            Expr::Unary { op, expr } => match op {
                UnOp::Ref | UnOp::RefMut => {
                    let res = self.resolve_place(expr);
                    if res.roots.is_empty() {
                        if is_literal_expr(expr) {
                            Ok(())
                        } else {
                            self.err(match ctx {
                                EscapeCtx::Return => {
                                    "cannot return a reference to a temporary value"
                                        .to_string()
                                }
                                EscapeCtx::BlockTail => {
                                    "borrowed value does not live long enough"
                                        .to_string()
                                }
                            })
                        }
                    } else {
                        let origins: Vec<Origin> = res
                            .roots
                            .into_iter()
                            .map(|(r, p)| Origin::Local(r, p))
                            .collect();
                        self.check_origins_escape(&origins, max_depth, ctx)
                    }
                }
                UnOp::Deref => {
                    if matches!(self.expr_ty(expr), Ty::Ref { .. }) {
                        self.err(match ctx {
                            EscapeCtx::Return => {
                                "cannot return a reference with unknown origin; \
                                 only references to function parameters may be returned"
                                    .to_string()
                            }
                            EscapeCtx::BlockTail => {
                                "borrowed value does not live long enough".to_string()
                            }
                        })
                    } else {
                        Ok(())
                    }
                }
                UnOp::Neg | UnOp::Not => Ok(()),
            },
            Expr::Call { callee, args } => {
                // The result may borrow from the call's reference-typed
                // arguments; check those. (Calls returning a plain value
                // or `()` carry no borrow out.)
                let ret = self.expr_ty(e);
                if !contains_ref(&ret) {
                    return Ok(());
                }
                if let Expr::Ident(name) = callee.as_ref() {
                    if matches!(name.as_str(), "println!" | "print!" | "panic!" | "String::from" | "assert!" | "assert_eq!" | "std::process::run_capture") {
                        return Ok(());
                    }
                }
                if let Some(recv) = self.receiver_borrow(callee) {
                    self.check_escaped_value(&recv, max_depth, ctx)?;
                }
                for arg in args {
                    if contains_ref(&self.expr_ty(arg)) {
                        self.check_escaped_value(arg, max_depth, ctx)?;
                    }
                }
                Ok(())
            }
            Expr::Index { base, .. } | Expr::Field { base, .. } => {
                self.check_escaped_value(base, max_depth, ctx)
            }
            Expr::Struct { fields, .. } => {
                for (_, v) in fields {
                    self.check_escaped_value(v, max_depth, ctx)?;
                }
                Ok(())
            }
            Expr::If {
                then_branch,
                else_branch,
                ..
            } => {
                if let Some(Stmt::Expr(e, false, _)) = then_branch.last() {
                    self.check_escaped_value(e, max_depth, ctx)?;
                }
                if let Some(e) = else_branch {
                    self.check_escaped_value(e, max_depth, ctx)?;
                }
                Ok(())
            }
            Expr::Block(stmts) | Expr::UnsafeBlock(stmts) => {
                if let Some(Stmt::Expr(e, false, _)) = stmts.last() {
                    self.check_escaped_value(e, max_depth, ctx)?;
                }
                Ok(())
            }
            Expr::RawAddr { .. } | Expr::Asm { .. } => Ok(()),
            Expr::Match { arms, .. } => {
                for arm in arms {
                    self.check_escaped_value(&arm.body, max_depth, ctx)?;
                }
                Ok(())
            }
            Expr::Try(expr) => self.check_escaped_value(expr, max_depth, ctx),
            Expr::Await(expr) => self.check_escaped_value(expr, max_depth, ctx),
            // v4.11: a closure value itself carries no borrow
            // (captures are owned by its environment).
            Expr::Closure { .. } => Ok(()),
        }
    }

    fn check_origins_escape(
        &self,
        origins: &[Origin],
        max_depth: usize,
        ctx: EscapeCtx,
    ) -> Result<(), BorrowError> {
        for o in origins {
            match o {
                Origin::Temp => {
                    return self.err(match ctx {
                        EscapeCtx::Return => {
                            "cannot return a reference to a temporary value".to_string()
                        }
                        EscapeCtx::BlockTail => {
                            "borrowed value does not live long enough".to_string()
                        }
                    });
                }
                Origin::Local(root, path) => {
                    if let Some(state) = self.vars.get(root) {
                        // v4.11: a reference to a capture would
                        // dangle when the closure environment is
                        // dropped; captures are not parameters.
                        if ctx == EscapeCtx::Return && state.capture {
                            return self.err(format!(
                                "cannot return a reference to captured variable `{}`: the capture is owned by the closure environment; return an owned value (clone it) instead",
                                state.name
                            ));
                        }
                        // Phase 5b: a reference into a Vec/array owned
                        // by this function must not escape it — the
                        // Vec's buffer is freed (and a stack array's
                        // frame is popped) when the function returns,
                        // so a returned slice into it would dangle. (A
                        // slice borrowed from a slice parameter is
                        // fine: its data is owned by the caller.)
                        if ctx == EscapeCtx::Return
                            && matches!(state.ty, Ty::Vec(_) | Ty::Array(..))
                        {
                            return self.err(format!(
                                "cannot return a reference into `{}` because it is owned by this function and dropped when the function returns; return an owned value instead",
                                state.name
                            ));
                        }
                        if state.depth > max_depth
                            || ctx == EscapeCtx::Return
                                && self.owned_by_fn(*root, path)
                        {
                            return self.err(match ctx {
                                EscapeCtx::Return => format!(
                                    "cannot return a reference to {} `{}`",
                                    if state.depth > max_depth {
                                        "local variable"
                                    } else {
                                        "parameter"
                                    },
                                    state.name
                                ),
                                EscapeCtx::BlockTail => format!(
                                    "borrowed value `{}` does not live long enough",
                                    state.name
                                ),
                            });
                        }
                    }
                }
                Origin::Unknown => {
                    return self.err(match ctx {
                        EscapeCtx::Return => {
                            "cannot return a reference with unknown origin; \
                             only references to function parameters may be returned"
                                .to_string()
                        }
                        EscapeCtx::BlockTail => {
                            "borrowed value does not live long enough".to_string()
                        }
                    });
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UseKind {
    Read,
    Move,
    Write,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EscapeCtx {
    Return,
    BlockTail,
}

/// Two place paths overlap when one is a prefix of the other — except
/// across a dereference: a reference value and its referent are different
/// storage, so `[]` and `[Deref]` do not overlap (copying a reference
/// while its referent is borrowed is fine, verified against rustc).
///
/// v4.12: `v[i]` and `v.f` on a reference `v` reach through it without a
/// written `*`, so where one path has a `Deref` and the other goes
/// straight on, the `Deref` is stepped over: `v[0]` overlaps `*v`, and
/// `v.f` overlaps `(*v).f` but not `(*v).g`.
fn paths_overlap(a: &[PathElem], b: &[PathElem]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
        } else if matches!(a[i], PathElem::Deref) {
            i += 1;
        } else if matches!(b[j], PathElem::Deref) {
            j += 1;
        } else {
            return false;
        }
    }
    if i < a.len() {
        return !matches!(a[i], PathElem::Deref);
    }
    if j < b.len() {
        return !matches!(b[j], PathElem::Deref);
    }
    true
}

/// v4.12.3: the type arguments of a generic call, from its argument
/// types. The type checker has accepted the call, so whatever does not
/// line up here (an array passed as a slice, say) is skipped.
fn bind_tparams(
    pat: &Ty,
    ty: &Ty,
    tparams: &[String],
    binds: &mut HashMap<String, Ty>,
) {
    match (pat, ty) {
        (Ty::Named(p, args), _) if args.is_empty() && tparams.contains(p) => {
            if *ty != Ty::Error && !binds.contains_key(p) {
                binds.insert(p.clone(), ty.clone());
            }
        }
        (Ty::Named(p, pa), Ty::Named(c, ca)) if p == c => {
            for (x, y) in pa.iter().zip(ca) {
                bind_tparams(x, y, tparams, binds);
            }
        }
        (Ty::Tuple(pa), Ty::Tuple(ca)) => {
            for (x, y) in pa.iter().zip(ca) {
                bind_tparams(x, y, tparams, binds);
            }
        }
        (Ty::Fn(pa, pr), Ty::Fn(ca, cr)) => {
            for (x, y) in pa.iter().zip(ca) {
                bind_tparams(x, y, tparams, binds);
            }
            bind_tparams(pr, cr, tparams, binds);
        }
        (Ty::Ref { inner: x, .. }, Ty::Ref { inner: y, .. })
        | (Ty::Box(x), Ty::Box(y))
        | (Ty::Range(x), Ty::Range(y))
        | (
            Ty::Vec(x) | Ty::Slice(x) | Ty::Array(x, _),
            Ty::Vec(y) | Ty::Slice(y) | Ty::Array(y, _),
        ) => bind_tparams(x, y, tparams, binds),
        _ => {}
    }
}

/// v4.12.3: a `&mut` anywhere in the type: writing through it reaches
/// storage the value does not own.
fn contains_mut_ref(ty: &Ty) -> bool {
    match ty {
        Ty::Ref { mutable: true, .. } => true,
        Ty::Ref { inner, .. }
        | Ty::Array(inner, _)
        | Ty::Slice(inner)
        | Ty::Vec(inner)
        | Ty::Box(inner) => contains_mut_ref(inner),
        Ty::Tuple(ts) | Ty::Named(_, ts) => ts.iter().any(contains_mut_ref),
        _ => false,
    }
}

/// v4.12.3: a lock guard anywhere in a value of the type. The guard
/// unlocks when the value is dropped, so the value is in use, and the
/// mutex borrowed, until then.
fn holds_guard(info: &ProgramInfo, ty: &Ty) -> bool {
    fn walk<'t>(info: &'t ProgramInfo, ty: &'t Ty, seen: &mut Vec<&'t str>) -> bool {
        match ty {
            Ty::Array(t, _) | Ty::Slice(t) | Ty::Vec(t) | Ty::Box(t) => walk(info, t, seen),
            Ty::Tuple(ts) => ts.iter().any(|t| walk(info, t, seen)),
            Ty::Named(n, ts) => {
                if n == "MutexGuard" || ts.iter().any(|t| walk(info, t, seen)) {
                    return true;
                }
                if seen.contains(&n.as_str()) {
                    return false;
                }
                seen.push(n);
                info.structs
                    .get(n)
                    .map_or(false, |fs| fs.iter().any(|(_, t)| walk(info, t, seen)))
                    || info.enums.get(n).map_or(false, |vs| {
                        vs.iter().any(|(_, ts)| ts.iter().any(|t| walk(info, t, seen)))
                    })
            }
            _ => false,
        }
    }
    walk(info, ty, &mut Vec::new())
}

/// The variable a loan is held by, or an id no variable has.
fn loan_holder(b: Borrower) -> VarId {
    match b {
        Borrower::Var(v) => v,
        _ => VarId::MAX,
    }
}

fn union_origins<I>(iters: I) -> Vec<Origin>
where
    I: Iterator<Item = Vec<Origin>>,
{
    let mut out: Vec<Origin> = Vec::new();
    for origins in iters {
        for o in origins {
            if !out.contains(&o) {
                out.push(o);
            }
        }
    }
    out
}

/// True for a literal value: borrowing one is constant promotion
/// (`&5`, `&"s"`), not a borrow of a temporary.
fn is_literal_expr(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Int(_) | Expr::Float(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_)
    )
}

/// Is `e` shaped like a place (a variable, a field/index of a place, or
/// a dereference)? Used to tell "a borrow of a place that does not
/// resolve (yet)" apart from "a borrow of a temporary".
/// v4.12.1: an argument that is only a borrow of a variable or of a part
/// of one (`v`, `&v`, `&mut v.f[i]`): it creates no other temporary (a
/// lock guard, say) that lives until the end of the statement.
fn is_plain_borrow(e: &Expr) -> bool {
    match e {
        Expr::Unary {
            op: UnOp::Ref | UnOp::RefMut,
            expr,
        } => is_plain_place(expr),
        e => is_plain_place(e),
    }
}

fn is_plain_place(e: &Expr) -> bool {
    match e {
        Expr::Ident(_) => true,
        Expr::Field { base, .. } => is_plain_place(base),
        Expr::Unary {
            op: UnOp::Deref,
            expr,
        } => is_plain_place(expr),
        Expr::Index { base, index } => {
            is_plain_place(base)
                && matches!(index.as_ref(), Expr::Ident(_) | Expr::Int(..))
        }
        _ => false,
    }
}

fn is_place_shaped(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Ident(_)
            | Expr::Field { .. }
            | Expr::Index { .. }
            | Expr::Unary {
                op: UnOp::Deref,
                ..
            }
    )
}

/// Split a numeric literal into (digits, suffix), mirroring the type
/// checker.
fn split_suffix(s: &str) -> (&str, Option<&str>) {
    let idx = s.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(s.len());
    let (digits, suffix) = s.split_at(idx);
    (digits, if suffix.is_empty() { None } else { Some(suffix) })
}

impl<'a> BChecker<'a> {
    // ---------- blocks / statements ----------

    fn check_block(
        &mut self,
        stmts: &[Stmt],
        dest: Dest,
        value_ctx: Option<Ctx>,
    ) -> Result<(), BorrowError> {
        self.check_block_ctx(stmts, dest, value_ctx, EscapeCtx::BlockTail)
    }

    /// Like `check_block`, but the block's tail value escapes with the
    /// given meaning (a function body's tail is its return value).
    fn check_block_ctx(
        &mut self,
        stmts: &[Stmt],
        dest: Dest,
        value_ctx: Option<Ctx>,
        escape_ctx: EscapeCtx,
    ) -> Result<(), BorrowError> {
        self.scopes.push(HashMap::new());
        let floor = std::mem::replace(&mut self.loan_floor, self.next_loan);
        let result = self.check_block_stmts(stmts, dest, value_ctx, escape_ctx);
        if value_ctx.is_none() {
            // No value leaves the block: its last statement is over.
            self.take_transient_since(self.loan_floor);
        }
        self.loan_floor = floor;
        let pop = self.pop_scope();
        result.and(pop)
    }

    fn check_block_stmts(
        &mut self,
        stmts: &[Stmt],
        dest: Dest,
        value_ctx: Option<Ctx>,
        escape_ctx: EscapeCtx,
    ) -> Result<(), BorrowError> {
        let n = stmts.len();
        for (i, stmt) in stmts.iter().enumerate() {
            if i + 1 == n {
                if let Stmt::Expr(e, false, _) = stmt {
                    if let Some(ctx) = value_ctx {
                        // Tail value: it flows out of the block.
                        self.stmt_preamble(stmt);
                        if !matches!(dest, Dest::Var(_)) {
                            // It escapes into a transient/escaped
                            // position: no borrow of a block-local may
                            // escape.
                            let max_depth = self.scopes.len() - 1;
                            self.check_escaped_value(e, max_depth, escape_ctx)?;
                        }
                        self.check_expr(e, ctx, dest)?;
                        continue;
                    }
                }
            }
            self.check_stmt(stmt)?;
        }
        Ok(())
    }

    /// Start-of-statement bookkeeping: a fresh sequence number, the
    /// current line, the statement's scope depth, and (Check pass) dropping
    /// loans whose holder is no longer live.
    fn stmt_preamble(&mut self, stmt: &Stmt) {
        self.seq += 1;
        if let Some(line) = stmt_line(stmt) {
            self.cur_line = line;
        }
        self.stmt_depth = self.scopes.len();
        if self.mode == Mode::Check {
            self.kill_dead_loans();
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> Result<(), BorrowError> {
        self.stmt_preamble(stmt);
        match stmt {
            Stmt::Let {
                name,
                value,
                ..
            } => {
                // Declare first (unbound) so the initializer is checked
                // before the new name comes into scope.
                let id = self.declare_unbound(name);
                let depth = self.vars.get(&id).map(|v| v.depth).unwrap_or(0);
                if let Some(v) = value {
                    // The new variable's borrow origins come from the
                    // initializer; they must outlive the new variable.
                    let origins = self.expr_borrow_of(v);
                    if self.mode == Mode::Check {
                        self.check_origins_store(&origins, depth)?;
                    }
                    if let Some(state) = self.vars.get_mut(&id) {
                        state.borrow_of = origins;
                    }
                    self.check_expr(v, Ctx::Move, Dest::Var(id))?;
                }
                self.bind(name, id);
                Ok(())
            }
            // v1.3: `let (a, b) = expr;` — declare every name
            // first (unbound, so the initializer cannot see them),
            // then move the whole tuple value in. Each name takes
            // the value's borrow origins (a conservative whole:
            // the tuple holds no per-element origin tracking, and
            // channel tuples hold no references at all).
            Stmt::LetTuple { names, value, .. } => {
                let ids: Vec<_> =
                    names.iter().map(|n| self.declare_unbound(n)).collect();
                let depth = ids
                    .first()
                    .and_then(|id| self.vars.get(id).map(|v| v.depth))
                    .unwrap_or(0);
                let origins = self.expr_borrow_of(value);
                if self.mode == Mode::Check {
                    self.check_origins_store(&origins, depth)?;
                }
                for id in &ids {
                    if let Some(state) = self.vars.get_mut(id) {
                        state.borrow_of = origins.clone();
                    }
                }
                // v4.12.3: every name that holds a reference holds the
                // borrows of the whole value.
                let refs: Vec<VarId> = ids
                    .iter()
                    .copied()
                    .filter(|id| {
                        self.vars.get(id).map_or(false, |v| {
                            contains_ref(&v.ty) || holds_guard(self.info, &v.ty)
                        })
                    })
                    .collect();
                let dest = refs.first().map_or(Dest::Transient, |v| Dest::Var(*v));
                self.check_expr(value, Ctx::Move, dest)?;
                for id in refs.iter().skip(1) {
                    self.transfer_loans(refs[0], Dest::Var(*id), true);
                }
                for (name, id) in names.iter().zip(ids.iter()) {
                    self.bind(name, *id);
                }
                Ok(())
            }
            Stmt::Return(expr, _) => {
                if let Some(e) = expr {
                    // The returned value escapes the function: only
                    // references to parameters may escape.
                    self.check_escaped_value(e, 1, EscapeCtx::Return)?;
                    self.check_expr(e, Ctx::Move, Dest::Transient)?;
                }
                self.diverged = true;
                Ok(())
            }
            Stmt::Break | Stmt::Continue => {
                if self.mode == Mode::Analyze {
                    let seq = self.seq;
                    self.loops[self.cur_loop].jumps.push(seq);
                }
                if self.mode == Mode::Check {
                    if !self.diverged && !self.loop_exits.is_empty() {
                        let st = self.flow_state();
                        if let Some(x) = self.loop_exits.last_mut() {
                            if matches!(stmt, Stmt::Break) {
                                x.breaks.push(st);
                            } else {
                                x.continues.push(st);
                            }
                        }
                    }
                    self.diverged = true;
                }
                Ok(())
            }
            Stmt::Expr(e, _, _) => {
                // An expression statement's value is evaluated and then
                // dropped: moves still happen, but borrows in it do not
                // escape anywhere.
                self.check_expr(e, Ctx::Drop, Dest::Transient)
            }
            Stmt::Assign {
                target,
                op,
                value,
                ..
            } => self.check_assign(target, *op, value),
        }
    }

    // ---------- assignment ----------

    fn check_assign(
        &mut self,
        target: &Expr,
        op: AssignOp,
        value: &Expr,
    ) -> Result<(), BorrowError> {
        match op {
            AssignOp::Assign => {
                // Check the target first (and, for a plain variable
                // target, end its old borrow: the old value is dropped).
                let kept = self.replaced.len();
                let dest = self.check_assign_target(target, true)?;
                let mark = self.next_loan;
                self.check_expr(value, Ctx::Move, dest)?;
                self.replaced.truncate(kept);
                if let Expr::Ident(name) = target {
                    if let Some(id) = self.lookup_var(name).filter(|id| self.is_guard(*id)) {
                        self.loans.retain(|l| {
                            l.born >= mark || l.borrower_as_var() != Some(id)
                        });
                    }
                    self.check_replace(name)?;
                }
                if self.mode == Mode::Check {
                    let origins = self.expr_borrow_of(value);
                    self.finish_assign(target, &origins)?;
                    if !matches!(target, Expr::Ident(_))
                        && contains_ref(&self.expr_ty(target))
                    {
                        // v4.12.3: a slot reached through a `&mut` is
                        // also a slot of the variable it points into.
                        let holders = self.base_var(target);
                        self.store_into(holders, &[], mark, &origins)?;
                    }
                }
                Ok(())
            }
            _ => {
                // Compound assignment reads the target's old value and
                // writes it back in place: no loan is ended, and the RHS
                // is only read.
                let _ = self.check_assign_target(target, false)?;
                self.check_expr(value, Ctx::Read, Dest::Transient)?;
                Ok(())
            }
        }
    }

    /// v4.12.3: `x = value;` once `value` is known: nothing that is read
    /// later may still borrow the old `x`.
    fn check_replace(&mut self, name: &str) -> Result<(), BorrowError> {
        let Some(id) = self.lookup_var(name) else {
            return Ok(());
        };
        if self.mode == Mode::Analyze {
            // A guard is unlocked here, so its old value counts as used.
            let guard = self.is_guard(id);
            let certain = self.scopes.len() == self.loops[self.cur_loop].depth;
            if guard || certain {
                self.record(id, !guard);
            }
            return Ok(());
        }
        let after = self.seq + 1;
        for loan in &self.loans {
            if loan.root != id || !paths_overlap(&loan.path, &[]) {
                continue;
            }
            let held = match loan.borrower {
                Borrower::Var(b) => b != id && self.is_live(b, after),
                Borrower::Transient => loan.born < self.loan_floor,
                Borrower::Escaped => true,
            };
            if held {
                return self.err(format!(
                    "cannot assign to `{name}` because it is borrowed"
                ));
            }
        }
        Ok(())
    }

    /// Check an assignment target place. `replacing` is true for plain
    /// `=` (the old value is dropped, so its borrow ends) and false for
    /// compound assignment (the old value is read and mutated in place).
    /// Returns the `Dest` the assigned value flows into.
    fn check_assign_target(
        &mut self,
        target: &Expr,
        replacing: bool,
    ) -> Result<Dest, BorrowError> {
        match target {
            Expr::Ident(name) => {
                let Some(id) = self.lookup_var(name) else {
                    return Ok(Dest::Transient);
                };
                if !replacing {
                    self.record_use(id);
                }
                if self.mode != Mode::Check {
                    return Ok(Dest::Var(id));
                }
                if !replacing {
                    for loan in &self.loans {
                        if loan.root == id && paths_overlap(&loan.path, &[]) {
                            return self.err(format!(
                                "cannot assign to `{name}` because it is borrowed"
                            ));
                        }
                    }
                    if let Some(state) = self.vars.get(&id) {
                        if state.moved {
                            return self.err(format!(
                                "use of moved value `{}` (moved at line {})",
                                state.name, state.moved_line
                            ));
                        }
                    }
                }
                // The guard in `x` stays locked until `x = value;` has
                // its value: see `check_assign`.
                if replacing && !self.is_guard(id) {
                    self.replaced.extend(
                        self.loans
                            .iter()
                            .filter(|l| l.borrower_as_var() == Some(id))
                            .cloned(),
                    );
                    self.kill_loans_of(id);
                }
                Ok(Dest::Var(id))
            }
            Expr::Field { base, .. } | Expr::Index { base, .. } => {
                if let Expr::Index { index, .. } = target {
                    self.check_expr(index, Ctx::Read, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                let res = self.resolve_place(target);
                if self.mode != Mode::Check {
                    return Ok(res
                        .roots
                        .first()
                        .map(|(r, _)| Dest::Var(*r))
                        .unwrap_or(Dest::Transient));
                }
                self.check_place_intermediates(&res)?;
                self.check_place_roots(&res.roots, UseKind::Write)?;
                Ok(res
                    .roots
                    .first()
                    .map(|(r, _)| Dest::Var(*r))
                    .unwrap_or(Dest::Transient))
            }
            Expr::Unary {
                op: UnOp::Deref,
                expr,
            } => {
                self.check_expr(expr, Ctx::Read, Dest::Transient)?;
                if self.mode != Mode::Check {
                    return Ok(Dest::Transient);
                }
                // The value is stored into the referent. If the
                // reference's owner is a single local variable, the
                // borrow flows into it; otherwise it escapes into an
                // untracked slot.
                if let Expr::Ident(name) = expr.as_ref() {
                    if let Some(id) = self.lookup_var(name) {
                        let origins = self
                            .vars
                            .get(&id)
                            .map(|v| v.borrow_of.clone())
                            .unwrap_or_default();
                        let locals: Vec<(VarId, Vec<PathElem>)> = origins
                            .into_iter()
                            .filter_map(|o| match o {
                                Origin::Local(r, p) => Some((r, p)),
                                _ => None,
                            })
                            .collect();
                        if locals.len() == 1 && locals[0].1.is_empty() {
                            return Ok(Dest::Var(locals[0].0));
                        }
                    }
                }
                Ok(Dest::Escaped)
            }
            _ => Ok(Dest::Transient),
        }
    }

    /// Record a completed plain assignment: the target's borrow origins
    /// become the assigned value's, and a moved variable is live again.
    fn finish_assign(&mut self, target: &Expr, origins: &[Origin]) -> Result<(), BorrowError> {
        match target {
            Expr::Ident(name) => {
                if let Some(id) = self.lookup_var(name) {
                    let depth = self.vars.get(&id).map(|v| v.depth).unwrap_or(0);
                    self.check_origins_store(origins, depth)?;
                    if let Some(state) = self.vars.get_mut(&id) {
                        state.borrow_of = origins.to_vec();
                        state.moved = false;
                    }
                }
                Ok(())
            }
            Expr::Field { .. } | Expr::Index { .. } | Expr::Unary { .. } => {
                let res = self.resolve_place(target);
                if res.roots.len() == 1 {
                    let (root, path) = res.roots[0].clone();
                    if path.is_empty() || matches!(target, Expr::Field { .. } | Expr::Index { .. }) {
                        let depth =
                            self.vars.get(&root).map(|v| v.depth).unwrap_or(0);
                        self.check_origins_store(origins, depth)?;
                        if let Some(state) = self.vars.get_mut(&root) {
                            for o in origins {
                                if !state.borrow_of.contains(o) {
                                    state.borrow_of.push(o.clone());
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    // ---------- patterns ----------

    /// Types of the bindings a pattern introduces, given the scrutinee's
    /// type (mirrors the type checker's `bind_pattern` type computation).
    fn collect_pattern_tys(&self, pat: &Pattern, scrut: &Ty, out: &mut Vec<Ty>) {
        match pat {
            Pattern::Wildcard | Pattern::Int(_) | Pattern::Bool(_) => {}
            Pattern::Ident(name) => {
                if name == "None" {
                    return;
                }
                if let Some(enum_name) = self.bare_unit_variant(name) {
                    if let Ty::Named(n, _) = scrut {
                        if n == &enum_name {
                            return;
                        }
                    }
                }
                out.push(scrut.clone());
            }
            Pattern::Tuple(pats) => {
                if let Ty::Tuple(elems) = scrut {
                    for (p, t) in pats.iter().zip(elems.iter()) {
                        self.collect_pattern_tys(p, t, out);
                    }
                }
            }
            Pattern::EnumVariant { name, args } => {
                let fields = self.variant_field_tys(name, scrut);
                for (p, t) in args.iter().zip(fields.iter()) {
                    self.collect_pattern_tys(p, t, out);
                }
            }
        }
    }

    /// Field types of an enum variant pattern, given the scrutinee type.
    fn variant_field_tys(&self, name: &str, scrut: &Ty) -> Vec<Ty> {
        match name {
            "Some" => match scrut {
                Ty::Named(n, a) if n == "Option" && a.len() == 1 => vec![a[0].clone()],
                _ => vec![],
            },
            "Ok" => match scrut {
                Ty::Named(n, a) if n == "Result" && a.len() == 2 => vec![a[0].clone()],
                _ => vec![],
            },
            "Err" => match scrut {
                Ty::Named(n, a) if n == "Result" && a.len() == 2 => vec![a[1].clone()],
                _ => vec![],
            },
            _ => match name.split_once("::") {
                Some((enum_name, variant)) => self
                    .info
                    .enums
                    .get(enum_name)
                    .and_then(|vs| vs.iter().find(|(n, _)| n == variant))
                    .map(|(_, f)| f.clone())
                    .unwrap_or_default(),
                None => vec![],
            },
        }
    }

    /// Declare the variables a pattern binds. `origins` are the borrow
    /// origins of the scrutinee's value (a binding takes part of it, so
    /// it conservatively inherits all of them).
    fn bind_pattern(
        &mut self,
        pat: &Pattern,
        scrut: &Ty,
        origins: &[Origin],
    ) -> Result<(), BorrowError> {
        match pat {
            Pattern::Wildcard | Pattern::Int(_) | Pattern::Bool(_) => Ok(()),
            Pattern::Ident(name) => {
                if name == "None" {
                    return Ok(());
                }
                if let Some(enum_name) = self.bare_unit_variant(name) {
                    if let Ty::Named(n, _) = scrut {
                        if n == &enum_name {
                            return Ok(());
                        }
                    }
                }
                let id = self.declare(name);
                if let Some(state) = self.vars.get_mut(&id) {
                    state.borrow_of = origins.to_vec();
                }
                Ok(())
            }
            Pattern::Tuple(pats) => {
                if let Ty::Tuple(elems) = scrut {
                    for (p, t) in pats.iter().zip(elems.iter()) {
                        self.bind_pattern(p, t, origins)?;
                    }
                }
                Ok(())
            }
            Pattern::EnumVariant { name, args } => {
                let fields = self.variant_field_tys(name, scrut);
                for (p, t) in args.iter().zip(fields.iter()) {
                    self.bind_pattern(p, t, origins)?;
                }
                Ok(())
            }
        }
    }

    /// A non-`Copy` binding in a `match` moves (part of) the scrutinee:
    /// mark a plain-variable scrutinee moved, error for a borrowed one.
    fn check_match_bindings(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
    ) -> Result<(), BorrowError> {
        let scrut_ty = self.expr_ty(scrutinee);
        let mut moves = false;
        for arm in arms {
            let mut bindings: Vec<Ty> = Vec::new();
            self.collect_pattern_tys(&arm.pattern, &scrut_ty, &mut bindings);
            if bindings.iter().any(|t| !is_copy(t)) {
                moves = true;
            }
        }
        if !moves {
            return Ok(());
        }
        match scrutinee {
            Expr::Ident(name) => {
                if let Some(id) = self.lookup_var(name) {
                    if self.vars.get(&id).map(|v| v.capture).unwrap_or(false) {
                        return self.err(format!(
                            "cannot move out of captured variable `{name}`: captures are borrowed inside the closure; clone it before matching to move the payload out"
                        ));
                    }
                    self.check_place_roots(&[(id, vec![])], UseKind::Move)?;
                    if let Some(state) = self.vars.get_mut(&id) {
                        state.moved = true;
                        state.moved_line = self.cur_line;
                    }
                }
                Ok(())
            }
            Expr::Unary {
                op: UnOp::Deref, ..
            } => self.err("cannot move out of borrowed content".to_string()),
            Expr::Field { .. } | Expr::Index { .. } => {
                let res = self.resolve_place(scrutinee);
                for (root, _) in &res.roots {
                    self.check_place_roots(&[(*root, vec![])], UseKind::Move)?;
                    if let Some(state) = self.vars.get_mut(root) {
                        state.moved = true;
                        state.moved_line = self.cur_line;
                    }
                }
                Ok(())
            }
            _ => Ok(()), // a temporary scrutinee: moving out of it is fine
        }
    }

    // ---------- loops ----------

    /// Start walking a loop; returns the loop around it.
    fn enter_loop(&mut self) -> usize {
        let l = self.next_loop;
        self.next_loop += 1;
        if self.mode == Mode::Analyze {
            self.loops.push(LoopInfo {
                parent: self.cur_loop,
                ..LoopInfo::default()
            });
        }
        std::mem::replace(&mut self.cur_loop, l)
    }

    fn exit_loop(&mut self, outer: usize) {
        self.seq += 1;
        if self.mode == Mode::Analyze {
            self.loops[self.cur_loop].end = self.seq;
        }
        self.cur_loop = outer;
    }

    /// Check a `for` iterator: by-value iteration moves a non-`Copy`
    /// iterator; iterating over a reference does not move it.
    fn check_for_iter(&mut self, iter: &Expr) -> Result<(), BorrowError> {
        if let Expr::Ident(name) = iter {
            if let Some(id) = self.lookup_var(name) {
                let ty = self.vars.get(&id).map(|v| v.ty.clone()).unwrap_or(Ty::Error);
                self.record_use(id);
                if self.mode == Mode::Check
                    && self.vars.get(&id).map(|v| v.capture).unwrap_or(false)
                    && !is_copy(&ty)
                {
                    return self.err(format!(
                        "cannot move out of captured variable `{name}`: captures are borrowed inside the closure; iterate over a clone or by reference"
                    ));
                }
                if self.mode == Mode::Check
                    && !is_copy(&ty)
                    && !matches!(ty, Ty::Ref { .. })
                {
                    self.check_place_roots(&[(id, vec![])], UseKind::Move)?;
                    if let Some(state) = self.vars.get_mut(&id) {
                        state.moved = true;
                        state.moved_line = self.cur_line;
                    }
                }
                return Ok(());
            }
            return Ok(());
        }
        self.check_expr(iter, Ctx::Read, Dest::Transient)?;
        if self.mode == Mode::Check {
            // `for v in &vec` with a non-`Copy` element type would move
            // the element out of borrowed content.
            if matches!(
                iter,
                Expr::Unary {
                    op: UnOp::Ref | UnOp::RefMut,
                    ..
                }
            ) {
                let elem = match self.expr_ty(iter) {
                    Ty::Ref { inner, .. } => match *inner {
                        Ty::Array(t, _) | Ty::Slice(t) | Ty::Vec(t) => *t,
                        _ => Ty::Error,
                    },
                    _ => Ty::Error,
                };
                if !is_copy(&elem) {
                    return self.err("cannot move out of borrowed content".to_string());
                }
            }
        }
        Ok(())
    }
}

impl<'a> BChecker<'a> {
    // ---------- expressions ----------

    /// v4.12.3: a value taken out of another one (`f(r)`, `v[i]`, `t.0`,
    /// `*p`, `v.pop()`, `e?`) and holding a reference holds the borrows
    /// of what it was taken out of: those of the call's arguments, and
    /// those of the variable the place starts from.
    fn check_expr(&mut self, e: &Expr, ctx: Ctx, dest: Dest) -> Result<(), BorrowError> {
        let derived = matches!(
            e,
            Expr::Call { .. }
                | Expr::Index { .. }
                | Expr::Field { .. }
                | Expr::Try(_)
                | Expr::Await(_)
                | Expr::Unary {
                    op: UnOp::Deref,
                    ..
                }
        );
        if !derived
            || self.mode != Mode::Check
            || ctx == Ctx::Read
            || !self.carries_borrow(&self.expr_ty(e))
        {
            return self.check_expr_inner(e, ctx, dest);
        }
        let mark = self.next_loan;
        self.check_expr_inner(e, ctx, dest)?;
        if let Some(from) = self.base_var(e) {
            if dest != Dest::Var(from) {
                self.transfer_loans(from, dest, true);
            }
        }
        self.adopt(mark, dest);
        Ok(())
    }

    fn check_expr_inner(
        &mut self,
        e: &Expr,
        ctx: Ctx,
        dest: Dest,
    ) -> Result<(), BorrowError> {
        match e {
            Expr::Int(_)
            | Expr::Float(_)
            | Expr::Str(_)
            | Expr::Char(_)
            | Expr::Bool(_) => Ok(()),
            Expr::Ident(name) => self.check_ident(name, ctx, dest),
            Expr::Tuple(elems) | Expr::Array(elems) => {
                for elem in elems {
                    self.check_expr(elem, ctx, dest)?;
                }
                Ok(())
            }
            Expr::Unary { op, expr } => match op {
                UnOp::Neg | UnOp::Not => {
                    self.check_expr(expr, Ctx::Read, Dest::Transient)
                }
                UnOp::Ref | UnOp::RefMut => {
                    self.check_borrow(expr, *op == UnOp::RefMut, dest)
                }
                UnOp::Deref => self.check_deref(expr, ctx, dest),
            },
            Expr::Binary { left, right, .. } => {
                self.check_expr(left, Ctx::Read, Dest::Transient)?;
                self.check_expr(right, Ctx::Read, Dest::Transient)
            }
            Expr::RawAddr { place, .. } => {
                // `&raw` creates no borrow: just check the place reads.
                self.check_expr(place, Ctx::Read, Dest::Transient)
            }
            Expr::Asm { operands, .. } => {
                for op in operands {
                    match op {
                        AsmOperand::In { expr, .. } => {
                            self.check_expr(expr, Ctx::Read, Dest::Transient)?
                        }
                        AsmOperand::Out { place, .. }
                        | AsmOperand::InOut { place, .. } => {
                            self.check_expr(place, Ctx::Read, Dest::Transient)?
                        }
                        AsmOperand::Const(e) => {
                            self.check_expr(e, Ctx::Read, Dest::Transient)?
                        }
                    }
                }
                Ok(())
            }
            Expr::Call { callee, args } => self.check_call(callee, args, dest),
            Expr::Index { base, index } => self.check_index(base, index, ctx, dest),
            Expr::Struct { fields, .. } => {
                for (_, v) in fields {
                    self.check_expr(v, ctx, dest)?;
                }
                Ok(())
            }
            Expr::Field { base, name } => self.check_field(base, name, ctx, dest),
            Expr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let mark = self.next_loan;
                self.check_expr(cond, Ctx::Read, Dest::Transient)?;
                // The condition is a finished value: its borrows end.
                self.take_transient_since(mark);
                let outer_left = self.diverged;
                let before = self.flow_state();
                self.diverged = false;
                if ctx == Ctx::Drop {
                    self.check_block(then_branch, Dest::Transient, None)?;
                } else {
                    self.check_block(then_branch, dest, Some(ctx))?;
                }
                let mut outs = vec![(self.flow_state(), self.diverged)];
                // Only one branch runs: the `else` branch does not see
                // the other one.
                self.set_flow_state(&before);
                self.diverged = false;
                if let Some(e) = else_branch {
                    if ctx == Ctx::Drop {
                        self.check_expr(e, Ctx::Drop, Dest::Transient)?;
                    } else {
                        self.check_expr(e, ctx, dest)?;
                    }
                }
                outs.push((self.flow_state(), self.diverged));
                self.join_flow(&before, outs);
                self.diverged = self.diverged || outer_left;
                Ok(())
            }
            Expr::Block(stmts) | Expr::UnsafeBlock(stmts) => {
                if ctx == Ctx::Drop {
                    // The block's value is discarded inside the block.
                    self.check_block(stmts, Dest::Transient, None)
                } else {
                    self.check_block(stmts, dest, Some(ctx))
                }
            }
            Expr::Loop(body) => {
                let outer = self.enter_loop();
                let r = self.check_loop_body(None, body, true);
                self.exit_loop(outer);
                r
            }
            Expr::While { cond, body } => {
                let outer = self.enter_loop();
                let r = self.check_loop_body(Some(cond), body, false);
                self.exit_loop(outer);
                r
            }
            Expr::For { var, iter, body } => {
                // The iterator is evaluated once, before the loop.
                let origins = self.expr_borrow_of(iter);
                let mark = self.next_loan;
                self.check_for_iter(iter)?;
                // The loop variable lives in its own scope (mirroring
                // the type checker: a scope for the variable, then the
                // body block).
                self.scopes.push(HashMap::new());
                let id = self.declare(var);
                if let Some(state) = self.vars.get_mut(&id) {
                    state.borrow_of = origins;
                }
                // Phase 7: iterating by value over a collection of
                // non-`Copy` elements (`for x in v` over
                // `Vec<String>`) borrows each element: the loop
                // variable must not be moved out of the loop, or
                // the collection would drop an already-moved
                // element. Mark it so `check_ident` rejects moves.
                let elem_ty = match self.expr_ty(iter) {
                    Ty::Vec(e) | Ty::Array(e, _) | Ty::Slice(e) => Some(*e),
                    Ty::Ref { inner, .. } => match inner.as_ref() {
                        Ty::Vec(e) | Ty::Array(e, _) | Ty::Slice(e) => {
                            Some((**e).clone())
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if elem_ty.map(|e| !is_copy(&e)).unwrap_or(false) {
                    if let Some(state) = self.vars.get_mut(&id) {
                        state.no_move = true;
                    }
                }
                let outer = self.enter_loop();
                // Phase 5b: a borrow created by the iterator (`for x
                // in &v`, or an argument borrow of a call that returns
                // the iterator) must stay live for the whole loop, not
                // just the iterator expression. Reassign its
                // (transient) loans to the loop variable, and keep the
                // loop variable live until the end of the loop even if
                // the body never uses it — the iteration itself reads
                // the borrowed value every time round. Without this a
                // `push` inside the body could realloc the Vec under
                // the running loop. (Conservative corner: `for x in
                // f(&v)` with `f` returning an owned Vec also freezes
                // `v` for the loop; bind the result first instead.)
                if self.mode == Mode::Check {
                    for loan in &mut self.loans {
                        if loan.born >= mark
                            && matches!(loan.borrower, Borrower::Transient)
                        {
                            loan.borrower = Borrower::Var(id);
                        }
                    }
                    // v4.12.3: `for x in v` over references (or over a
                    // reference to the collection) keeps `v`'s borrows.
                    if let Some(from) = self.base_var(iter) {
                        if contains_ref(&self.expr_ty(iter)) {
                            self.transfer_loans(from, Dest::Var(id), true);
                        }
                    }
                }
                self.record_use(id);
                let r = self.check_loop_body(None, body, false);
                self.exit_loop(outer);
                let pop = self.pop_scope();
                r.and(pop)
            }
            Expr::Match { scrutinee, arms } => {
                let scrut_origins = self.expr_borrow_of(scrutinee);
                let mark = self.next_loan;
                self.check_expr(scrutinee, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    self.check_match_bindings(scrutinee, arms)?;
                }
                let scrut_ty = self.expr_ty(scrutinee);
                let outer_left = self.diverged;
                // The scrutinee's borrows last for the whole `match`
                // when its value holds a reference or a guard (the
                // patterns bind into it), except in a `None` arm.
                // Otherwise a block arm starts without them.
                let scrut_loans = self.take_transient_since(mark);
                let scrut_ref = self.carries_borrow(&scrut_ty);
                let scrut_var = self.base_var(scrutinee);
                // v1.1 (DOGFOOD item 1): like `if`, each arm starts from
                // the state before the `match`.
                let before = self.flow_state();
                let mut outs = Vec::new();
                for arm in arms {
                    self.set_flow_state(&before);
                    self.diverged = false;
                    let none = matches!(&arm.pattern, Pattern::Ident(n) if n == "None");
                    if (scrut_ref && !none) || !matches!(arm.body, Expr::Block(_)) {
                        self.loans.extend(scrut_loans.iter().cloned());
                    }
                    self.scopes.push(HashMap::new());
                    self.bind_pattern(&arm.pattern, &scrut_ty, &scrut_origins)?;
                    if self.mode == Mode::Check && scrut_ref {
                        self.lend_to_bindings(scrut_var, &scrut_loans);
                    }
                    let r = if ctx == Ctx::Drop {
                        self.check_expr(&arm.body, Ctx::Drop, Dest::Transient)
                    } else {
                        self.check_expr(&arm.body, ctx, dest)
                    };
                    let pop = self.pop_scope();
                    r.and(pop)?;
                    outs.push((self.flow_state(), self.diverged));
                }
                if !outs.is_empty() {
                    self.join_flow(&before, outs);
                }
                self.diverged = self.diverged || outer_left;
                Ok(())
            }
            Expr::Range { start, end, .. } => {
                self.check_expr(start, Ctx::Read, Dest::Transient)?;
                self.check_expr(end, Ctx::Read, Dest::Transient)
            }
            Expr::Cast { expr, .. } => {
                self.check_expr(expr, Ctx::Read, Dest::Transient)
            }
            Expr::Try(expr) => {
                // Phase 7: `?` unwraps the value and frees the
                // `Option`/`Result` box on success, so the operand
                // is always moved, even in a `Read` context — the
                // variable must be marked moved here, or the IR
                // would free a box the borrow checker still thinks
                // is live.
                self.check_expr(expr, Ctx::Move, Dest::Transient)
            }
            // v4.0: `.await` consumes the future (a second await
            // on the same future is a use-after-move error).
            Expr::Await(expr) => self.check_expr(expr, Ctx::Move, Dest::Transient),
            // v4.11: closure literal — captures are uses here,
            // the body is its own unit (see check_closure_expr).
            Expr::Closure { id, body, line, .. } => {
                self.check_closure_expr(*id, body, *line)
            }
        }
    }

    /// Use a variable as a value. A read is blocked only by a mutable
    /// loan, and so is a copy (v4.12); a move is blocked by any loan. A
    /// `Move` value is
    /// marked moved and its loans transfer to the destination; a `Copy`
    /// value stays live and its loans are duplicated there.
    fn check_ident(&mut self, name: &str, ctx: Ctx, dest: Dest) -> Result<(), BorrowError> {
        let Some(id) = self.lookup_var(name) else {
            return Ok(()); // a const or an unknown name: no tracking
        };
        self.record_use(id);
        if self.mode != Mode::Check {
            return Ok(());
        }
        // Phase 7: a `for`-loop variable over non-`Copy` elements
        // borrows its element from the collection — it may be read
        // (and copied out when `Copy`), but never moved.
        if matches!(ctx, Ctx::Move | Ctx::Drop) {
            if let Some(state) = self.vars.get(&id) {
                if state.capture && !is_copy(&state.ty) {
                    return self.err(format!(
                        "cannot move out of captured variable `{name}`: captures are borrowed inside the closure and it may be called again; clone it (`{name}.clone()`) to get an owned copy"
                    ));
                }
                if state.no_move {
                    return self.err(format!(
                        "cannot move the loop variable `{name}` out of the `for` loop; it borrows an element of the collection"
                    ));
                }
            }
        }
        match ctx {
            Ctx::Read => self.check_place_roots(&[(id, vec![])], UseKind::Read),
            Ctx::Move | Ctx::Drop => {
                let copy = self
                    .vars
                    .get(&id)
                    .map(|v| is_copy(&v.ty))
                    .unwrap_or(true);
                let kind = if copy { UseKind::Read } else { UseKind::Move };
                self.check_place_roots(&[(id, vec![])], kind)?;
                if copy {
                    self.transfer_loans(id, dest, true);
                } else {
                    if let Some(state) = self.vars.get_mut(&id) {
                        state.moved = true;
                        state.moved_line = self.cur_line;
                    }
                    self.transfer_loans(id, dest, false);
                }
                Ok(())
            }
        }
    }

    /// `&place` / `&mut place`.
    fn check_borrow(
        &mut self,
        operand: &Expr,
        mutable: bool,
        dest: Dest,
    ) -> Result<(), BorrowError> {
        // v4.10: `&s[a..b]` is an owned String copy, not a borrow.
        if let Expr::Index { base, index } = operand {
            if matches!(index.as_ref(), Expr::Range { .. })
                && matches!(
                    strip_refs(self.expr_ty(base)),
                    Ty::String | Ty::Str
                )
            {
                return self.check_expr(operand, Ctx::Move, dest);
            }
        }
        if self.mode == Mode::Analyze {
            // Walk the operand as a place (records uses of the root and
            // of index expressions) or as a value if it is not a place.
            return self.walk_place_parts(operand);
        }
        let res = self.resolve_place(operand);
        if res.roots.is_empty() {
            // Not a place: a borrow of a literal is constant promotion
            // (no loan); anything else is a borrow of a temporary.
            if is_literal_expr(operand) {
                return Ok(());
            }
            self.check_expr(operand, Ctx::Read, Dest::Transient)?;
            if let Dest::Var(_) = dest {
                return self.err(
                    "cannot store a reference to a temporary value; \
                     the temporary is dropped at the end of this statement"
                        .to_string(),
                );
            }
            return Ok(());
        }
        // Walk index expressions inside the place.
        self.walk_place_parts(operand)?;
        // The intermediates are read (dereferenced) here.
        self.check_place_intermediates(&res)?;
        // Borrowing a moved place is an error.
        for (root, _) in &res.roots {
            if let Some(state) = self.vars.get(root) {
                if state.moved {
                    return self.err(format!("borrow of moved value `{}`", state.name));
                }
            }
        }
        self.create_borrow(&res, mutable, dest, self.cur_line)
    }

    /// `*e`: reading through a reference only uses the reference; moving
    /// the referent out is an error unless it is `Copy` (a `Box` is
    /// moved instead, which is allowed).
    fn check_deref(
        &mut self,
        operand: &Expr,
        ctx: Ctx,
        dest: Dest,
    ) -> Result<(), BorrowError> {
        if self.mode == Mode::Analyze {
            return self.check_expr(operand, Ctx::Read, Dest::Transient);
        }
        let op_ty = self.expr_ty(operand);
        match ctx {
            Ctx::Read => self.check_expr(operand, Ctx::Read, Dest::Transient),
            Ctx::Move | Ctx::Drop => {
                if matches!(op_ty, Ty::Box(_)) {
                    self.check_expr(operand, Ctx::Move, dest)
                } else if matches!(op_ty, Ty::Ref { .. } | Ty::RawPtr { .. }) {
                    self.check_expr(operand, Ctx::Read, Dest::Transient)?;
                    let inner = match op_ty {
                        Ty::Ref { inner, .. } | Ty::RawPtr { inner, .. } => *inner,
                        _ => Ty::Error,
                    };
                    if !is_copy(&inner) {
                        return self.err(
                            "cannot move out of borrowed content".to_string()
                        );
                    }
                    Ok(())
                } else if let Ty::Named(n, a) = &op_ty {
                    if n == "MutexGuard" && a.len() == 1 {
                        // v1.2: moving the protected value out of a
                        // guard would leave the mutex box holding a
                        // moved value (use-after-free for the next
                        // locker). Only `Copy` values may be copied
                        // out; anything else must be cloned or read
                        // in place.
                        self.check_expr(operand, Ctx::Read, Dest::Transient)?;
                        if !is_copy(&a[0]) {
                            return self.err(
                                "cannot move out of a mutex guard; the protected value stays in the mutex"
                                    .to_string(),
                            );
                        }
                        return Ok(());
                    }
                    self.check_expr(operand, Ctx::Read, Dest::Transient)
                } else {
                    self.check_expr(operand, Ctx::Read, Dest::Transient)
                }
            }
        }
    }

    /// `a[i]`: indexing reads the container; moving the element out is
    /// an error for non-`Copy` elements.
    fn check_index(
        &mut self,
        base: &Expr,
        index: &Expr,
        ctx: Ctx,
        dest: Dest,
    ) -> Result<(), BorrowError> {
        self.check_expr(index, Ctx::Read, Dest::Transient)?;
        if self.mode == Mode::Analyze {
            return self.check_expr(base, Ctx::Read, Dest::Transient);
        }
        self.check_expr(base, Ctx::Read, Dest::Transient)?;
        if matches!(ctx, Ctx::Move | Ctx::Drop) {
            let elem = match strip_refs(self.expr_ty(base)) {
                Ty::Array(t, _) | Ty::Slice(t) | Ty::Vec(t) => *t,
                _ => Ty::Error,
            };
            if !is_copy(&elem) {
                let what = match base {
                    Expr::Ident(name) => name.clone(),
                    _ => "value".to_string(),
                };
                return self.err(format!("cannot move out of index of `{what}`"));
            }
        }
        let _ = dest;
        Ok(())
    }

    /// `p.x` / `t.0`: the base is read; moving a non-`Copy` field out of
    /// an owned value is approximated as moving the whole place (Rust
    /// allows the partial move), and moving one out through a reference
    /// is an error.
    fn check_field(
        &mut self,
        base: &Expr,
        name: &str,
        ctx: Ctx,
        dest: Dest,
    ) -> Result<(), BorrowError> {
        if self.mode == Mode::Analyze {
            return self.check_expr(base, Ctx::Read, Dest::Transient);
        }
        self.check_expr(base, Ctx::Read, Dest::Transient)?;
        if matches!(ctx, Ctx::Move | Ctx::Drop) {
            let field_ty = self.field_ty(base, name);
            if !is_copy(&field_ty) {
                let base_ty = self.expr_ty(base);
                if matches!(base_ty, Ty::Ref { .. } | Ty::Box(_)) {
                    return self.err(
                        "cannot move out of borrowed content".to_string()
                    );
                }
                if let Expr::Ident(vname) = base {
                    if let Some(id) = self.lookup_var(vname) {
                        if self.vars.get(&id).map(|v| v.capture).unwrap_or(false) {
                            return self.err(format!(
                                "cannot move out of captured variable `{vname}`: captures are borrowed inside the closure; clone the field to get an owned copy"
                            ));
                        }
                        self.check_place_roots(&[(id, vec![])], UseKind::Move)?;
                        if let Some(state) = self.vars.get_mut(&id) {
                            state.moved = true;
                            state.moved_line = self.cur_line;
                        }
                        self.transfer_loans(id, dest, false);
                    }
                }
                // A non-variable base is a temporary: moving the field
                // out of it is fine.
            }
        }
        Ok(())
    }

    /// Type of the field `name` of the value `base` (struct field or
    /// tuple element), or `Ty::Error` when unknown. B0a: a generic
    /// struct's field types mention its parameters, so substitute
    /// the concrete arguments — `Pair<i32>` has field `a: i32`
    /// (Copy), not `a: T` (which would wrongly move the whole
    /// struct on a field read).
    fn field_ty(&self, base: &Expr, name: &str) -> Ty {
        let bt = strip_refs(self.expr_ty(base));
        match bt {
            Ty::Named(sname, args) => self
                .info
                .structs
                .get(&sname)
                .and_then(|fields| {
                    fields.iter().find(|(n, _)| n == name).map(|(_, t)| {
                        if args.is_empty() {
                            t.clone()
                        } else if let Some(params) = self.info.generic_structs.get(&sname) {
                            let bindings: HashMap<String, Ty> = params
                                .iter()
                                .cloned()
                                .zip(args.iter().cloned())
                                .collect();
                            crate::typecheck::subst_ty(t, &bindings)
                        } else {
                            t.clone()
                        }
                    })
                })
                .unwrap_or(Ty::Error),
            Ty::Tuple(elems) => name
                .parse::<usize>()
                .ok()
                .and_then(|i| elems.get(i).cloned())
                .unwrap_or(Ty::Error),
            _ => Ty::Error,
        }
    }

    /// v4.11: check a closure literal (docs/design/V4.11.md
    /// §2.1/§3). Captures are uses of the enclosing locals at
    /// the literal (copy for `Copy`, move otherwise); the body
    /// is then checked as its own function-like unit whose
    /// scope holds only the parameters (owned) and the captures
    /// (borrowed, read-only, never moved out).
    fn check_closure_expr(
        &mut self,
        id: usize,
        body: &Expr,
        line: usize,
    ) -> Result<(), BorrowError> {
        let Some(info) = self
            .info
            .check_info
            .closures
            .iter()
            .find(|c| c.id == id)
            .cloned()
        else {
            return self.err(format!(
                "internal error: closure {id} has no type-checker record"
            ));
        };
        // Capture uses in the enclosing function.
        for (name, _ty) in &info.captures {
            if let Some(var) = self.lookup_var(name) {
                let copy = self
                    .vars
                    .get(&var)
                    .map(|v| is_copy(&v.ty))
                    .unwrap_or(true);
                let ctx = if copy { Ctx::Read } else { Ctx::Move };
                self.check_ident(name, ctx, Dest::Transient)?;
            }
        }
        // Body unit: fresh scopes (params + captures at depth 1,
        // mirroring the type checker), its own loop, and the
        // closure's var_types key. Statement sequence numbers
        // keep counting so Analyze/Check liveness lines up.
        let saved_scopes =
            std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let closure_fn_name = format!("{}#closure{id}", self.cur_fn);
        let saved_fn = std::mem::replace(&mut self.cur_fn, closure_fn_name);
        // A `break` cannot leave it and no assignment in it is certain
        // to run, so for liveness it is a loop without a body depth.
        let outer_loop = self.enter_loop();
        let saved_exits = std::mem::take(&mut self.loop_exits);
        let saved_left = std::mem::replace(&mut self.diverged, false);
        let saved_stmt_depth = self.stmt_depth;
        let saved_line = self.cur_line;
        self.cur_line = line;
        for (pname, _pty, _mutable) in &info.params {
            let pid = self.declare(pname);
            if let Some(state) = self.vars.get_mut(&pid) {
                if matches!(state.ty, Ty::Ref { .. }) {
                    state.borrow_of =
                        vec![Origin::Local(pid, vec![PathElem::Deref])];
                } else if contains_ref(&state.ty) {
                    state.borrow_of =
                        vec![Origin::Local(pid, vec![PathElem::Deref])];
                }
            }
        }
        for (name, _ty) in &info.captures {
            let cid = self.declare(name);
            if let Some(state) = self.vars.get_mut(&cid) {
                state.capture = true;
                state.no_move = true;
            }
        }
        let result = match body {
            Expr::Block(stmts) => self.check_block_ctx(
                stmts,
                Dest::Transient,
                Some(Ctx::Move),
                EscapeCtx::Return,
            ),
            expr => {
                let esc = self.check_escaped_value(expr, 1, EscapeCtx::Return);
                match esc {
                    Ok(()) => self.check_expr(expr, Ctx::Move, Dest::Transient),
                    Err(e) => Err(e),
                }
            }
        };
        // Loans rooted in the closure's own variables die with
        // the call; outer loans are untouched.
        let closure_vars: HashSet<VarId> = self
            .scopes
            .iter()
            .flat_map(|s| s.values().copied())
            .collect();
        self.loans.retain(|l| {
            !closure_vars.contains(&l.root)
                && !matches!(l.borrower, Borrower::Var(b) if closure_vars.contains(&b))
        });
        self.scopes = saved_scopes;
        self.cur_fn = saved_fn;
        self.exit_loop(outer_loop);
        self.loop_exits = saved_exits;
        self.diverged = saved_left;
        self.stmt_depth = saved_stmt_depth;
        self.cur_line = saved_line;
        result
    }

    /// v4.11: check an adapter/`sort_by` callable argument: a
    /// bare fn name is not a value; a closure literal's captures
    /// are uses here; a `fn`-typed value is borrowed for the
    /// call (not moved). Capturing the adapter's own source
    /// variable is rejected — the source is borrowed (or, for
    /// `sort_by`, mutated) while the closure runs.
    fn check_callable_arg(
        &mut self,
        base: &Expr,
        arg: &Expr,
        ctx_name: &str,
    ) -> Result<(), BorrowError> {
        if let Expr::Closure { id, .. } = arg {
            if let Expr::Ident(base_name) = base {
                if let Some(info) = self
                    .info
                    .check_info
                    .closures
                    .iter()
                    .find(|c| c.id == *id)
                {
                    if info.captures.iter().any(|(n, _)| n == base_name) {
                        return self.err(format!(
                            "cannot capture `{base_name}` in a closure passed to `{ctx_name}` on `{base_name}` itself; copy what the closure needs into a local first"
                        ));
                    }
                }
            }
        }
        if let Expr::Ident(name) = arg {
            if self.lookup_var(name).is_none()
                && self.info.fns.contains_key(name)
            {
                return Ok(()); // bare function name, not a value
            }
        }
        self.check_expr(arg, Ctx::Read, Dest::Transient)
    }

    /// v4.12: the parameter types of the free function `name` (an
    /// inherent method included), for `check_call_arg`. Empty when
    /// the function returns something that holds a reference: the
    /// result may borrow from an argument, so a `&mut` argument
    /// stays a move there and must be reborrowed by hand.
    fn reborrow_params(&self, name: &str) -> Vec<Ty> {
        match self.info.fns.get(name) {
            Some(sig) if !contains_ref(&sig.ret) => {
                sig.params.iter().map(|(_, t)| t.clone()).collect()
            }
            _ => vec![],
        }
    }

    /// v4.12.1: whether no borrow passed to the free function `name` can
    /// outlive the call: neither the result nor anything reachable from
    /// a parameter can hold a reference (or a lock guard).
    fn call_ends_borrows(&self, name: &str) -> bool {
        let Some(sig) = self.info.fns.get(name) else {
            return false;
        };
        self.holds_no_borrow(&sig.ret)
            && sig.params.iter().all(|(_, t)| match t {
                Ty::Ref { inner, .. } => self.holds_no_borrow(inner),
                t => self.holds_no_borrow(t),
            })
    }

    /// v4.12.1: a type whose values certainly hold no reference and no
    /// lock guard. A type parameter may stand for `&T`, and `dyn` /
    /// `impl` / `fn` hide what they hold: all of those answer no.
    fn holds_no_borrow(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Int(_) | Ty::Float(_) | Ty::Bool | Ty::Char | Ty::Unit
            | Ty::Str | Ty::String => true,
            Ty::Array(t, _) | Ty::Slice(t) | Ty::Vec(t) | Ty::Box(t) => {
                self.holds_no_borrow(t)
            }
            Ty::Tuple(ts) => ts.iter().all(|t| self.holds_no_borrow(t)),
            Ty::Named(n, ts) => {
                (matches!(n.as_str(), "Option" | "Result" | "HashMap")
                    || self.info.structs.contains_key(n)
                    || self.info.enums.contains_key(n))
                    && ts.iter().all(|t| self.holds_no_borrow(t))
            }
            _ => false,
        }
    }

    /// v4.12: a call argument. A `&mut T` variable passed where the
    /// parameter is a reference is reborrowed for the call, exactly
    /// as if `&mut *v` (or `&*v` for a `&T` parameter) had been
    /// written, so `v` stays usable afterwards. Anything else moves.
    fn check_call_arg(
        &mut self,
        arg: &Expr,
        param: Option<&Ty>,
    ) -> Result<(), BorrowError> {
        if let (Expr::Ident(_), Some(Ty::Ref { mutable, .. })) = (arg, param) {
            if matches!(self.expr_ty(arg), Ty::Ref { mutable: true, .. }) {
                let place = Expr::Unary {
                    op: UnOp::Deref,
                    expr: Box::new(arg.clone()),
                };
                return self.check_borrow(&place, *mutable, Dest::Transient);
            }
        }
        self.check_expr(arg, Ctx::Move, Dest::Transient)
    }

    /// A call: `println!`/`print!`/`panic!` only read their arguments;
    /// `vec!` and enum variant constructors store theirs into the
    /// result (so the destination propagates); a plain function call
    /// consumes its arguments (a moved borrow ends with the call).
    fn check_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        dest: Dest,
    ) -> Result<(), BorrowError> {
        // v4.11: calling a closure variable borrows it (it may
        // be called again); arguments move like a plain call.
        if let Expr::Ident(name) = callee {
            if let Some(id) = self.lookup_var(name) {
                if matches!(
                    self.vars.get(&id).map(|v| &v.ty),
                    Some(Ty::Fn(_, _))
                ) {
                    self.check_ident(name, Ctx::Read, Dest::Transient)?;
                    let mark = self.next_loan;
                    for arg in args {
                        self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                    }
                    return self.store_args(&args.iter().collect::<Vec<_>>(), mark);
                }
            }
        }
        if let Expr::Ident(name) = callee {
            match name.as_str() {
                "println!" | "print!" | "panic!" | "eprintln!" | "eprint!"
                | "assert!" | "assert_eq!" | "std::process::run_capture" => {
                    // v4.5: assert operands/conditions and
                    // run_capture arguments are only read
                    // (borrowed), never moved.
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                "vec!" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Move, dest)?;
                    }
                    return Ok(());
                }
                "String::from" | "String::new" | "String::with_capacity" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                // `std::net` (docs/design/NET.md §1.7): `String::from_utf8`
                // moves its `Vec<u8>` argument in (the bytes are
                // consumed whether validation succeeds or not).
                "String::from_utf8" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                    }
                    return Ok(());
                }
                // B0b: `format!` only reads its arguments, and the
                // `std::fs` / `std::env` builtins only read theirs
                // (a `write` does not move its content, so the
                // content stays usable afterwards).
                "format!" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                "std::env::args"
                | "std::fs::read_to_string"
                | "std::fs::write"
                | "std::fs::write_bytes"
                | "std::fs::append"
                | "std::fs::append_bytes"
                | "std::time::unix_now"
                | "std::time::unix_now_parts"
                | "std::time::unix_now_millis"
                | "std::time::monotonic_nanos"
                | "std::time::elapsed_nanos"
                | "std::time::elapsed_millis"
                | "std::fs::set_executable"
                | "std::fs::create_dir_all"
                | "std::fs::read_dir"
                | "std::env::current_dir"
                | "std::io::read_stdin_line"
                | "std::io::read_stdin_bytes"
                | "std::io::read_fd"
                | "std::io::write_fd"
                | "std::io::close_fd"
                | "__ferra_io_open"
                | "std::process::spawn"
                | "std::process::spawn_pipe"
                | "std::process::wait"
                | "std::process::id"
                | "std::process::exit" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                // `std::net` (docs/design/NET.md §1.1): the socket bind /
                // connect associated functions only read their
                // `&str` address argument.
                "std::net::TcpListener::bind"
                | "std::net::TcpStream::connect"
                | "std::net::UdpSocket::bind" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                "Some" | "Ok" | "Err" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Move, dest)?;
                    }
                    return Ok(());
                }
                // v1.2: `std::thread::spawn(f, arg)` — the first
                // argument is a function name, not a value; the
                // second is moved into the new thread.
                "std::thread::spawn" => {
                    if let Some(arg) = args.get(1) {
                        self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                    }
                    return Ok(());
                }
                // v3.2: `std::thread::scope(f, &x)` — the first
                // argument is a function name, not a value; the
                // second is a borrow of its owner for the duration
                // of the call (the ordinary call-argument borrow
                // machinery — see `check_borrow` — with the
                // thread-boundary reference ban exempted, because
                // the join is inside the call).
                "std::thread::scope" => {
                    if let Some(arg) = args.get(1) {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                // v3.2: `std::thread::sleep(ms)` only reads its
                // argument; `yield_now()` and
                // `unbounded_channel()` take none.
                "std::thread::sleep" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                "std::thread::yield_now"
                | "std::sync::mpsc::unbounded_channel" => {
                    return Ok(());
                }
                // v3.2: `std::sync::mpsc::select(&rx1, &rx2)` —
                // both arguments are borrows, checked as reads.
                "std::sync::mpsc::select" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                // v1.3: `std::sync::mpsc::channel(cap)` — the
                // capacity is only read.
                "std::sync::mpsc::channel" => {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                    return Ok(());
                }
                _ => {}
            }
            if name.ends_with('!') {
                // Unknown macro: the type checker already rejected it.
                for arg in args {
                    self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                }
                return Ok(());
            }
            if let Some((enum_name, _)) = name.split_once("::") {
                if self.info.enums.contains_key(enum_name) {
                    // Enum variant constructor: arguments flow into the
                    // constructed value.
                    for arg in args {
                        self.check_expr(arg, Ctx::Move, dest)?;
                    }
                    return Ok(());
                }
            }
            let params = self.reborrow_params(name);
            let ends = self.call_ends_borrows(name);
            let mut ended: Vec<(usize, usize)> = Vec::new();
            let first = self.next_loan;
            for (i, arg) in args.iter().enumerate() {
                let mark = self.next_loan;
                self.check_call_arg(arg, params.get(i))?;
                if ends && is_plain_borrow(arg) {
                    ended.push((mark, self.next_loan));
                }
            }
            // v4.12.1: the call is over and kept none of its arguments,
            // so their borrows end here, not with the statement:
            // `size(&mut v) + size(&mut v)`.
            self.loans.retain(|l| {
                !matches!(l.borrower, Borrower::Transient)
                    || !ended.iter().any(|&(a, b)| l.born >= a && l.born < b)
            });
            return self.store_args(&args.iter().collect::<Vec<_>>(), first);
        }
        // Phase 5b: `v.push(x)` mutates the Vec in place (it may
        // realloc), so the base is a *write* use: it conflicts with
        // any live borrow of the Vec, and with a moved Vec. In the
        // Analyze pass only the uses are recorded. B0b: the same
        // holds for `s.push_str(x)` / `s.push(c)` on a `String`
        // (the argument is only read, not moved).
        if let Expr::Field { base, name } = callee {
            if name == "push_str" {
                for arg in args {
                    self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                }
                return Ok(());
            }
            if name == "sort" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                }
                return Ok(());
            }
            // v4.10: mutating Vec/String batch methods are write
            // uses of the base (like push); arguments move only
            // for `insert`'s element (handled by the insert arm
            // below, which also covers Vec::insert). sort_by's
            // function name is not a value.
            if matches!(
                name.as_str(),
                "pop" | "swap_remove" | "truncate" | "clear"
                    | "reserve" | "push_byte" | "sort_by"
            ) {
                if name == "sort_by" {
                    // v4.11: the comparator may be a closure
                    // (captures are uses) or a `fn` value
                    // (borrowed); a bare fn name is not a value.
                    if let Some(arg) = args.first() {
                        self.check_callable_arg(base, arg, "sort_by")?;
                    }
                } else {
                    for arg in args {
                        self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                    }
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                }
                return Ok(());
            }
            if name == "capacity" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                return Ok(());
            }
            // v4.7: buffered reader/writer methods mutate the
            // receiver (write use); arguments are only read.
            // `write` here is only reached for BufWriter (an
            // inherent `write` is rewritten in expand; raw
            // pointer write is handled by type in typecheck but
            // also lands here — a write use of the pointer
            // place is conservative and sound).
            if matches!(
                name.as_str(),
                "read_line" | "read_bytes" | "write_line" | "flush"
            ) {
                for arg in args {
                    self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                }
                return Ok(());
            }
            // v4.7 adapters borrow the source Vec; v4.11 the
            // callable may be a closure (captures are uses) or a
            // `fn` value (borrowed for the call). fold's init is
            // moved. collect() reads the source.
            if name == "map" || name == "filter" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if let Some(arg) = args.first() {
                    self.check_callable_arg(base, arg, name)?;
                }
                return Ok(());
            }
            if name == "fold" {
                if let Some(init) = args.first() {
                    self.check_expr(init, Ctx::Move, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if let Some(arg) = args.get(1) {
                    self.check_callable_arg(base, arg, name)?;
                }
                return Ok(());
            }
            if name == "collect" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                return Ok(());
            }
            if name == "push" {
                let mark = self.next_loan;
                for arg in args {
                    self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                    self.store_method_args(base, args, mark)?;
                }
                return Ok(());
            }
            // B0c (G-10): `m.insert(k, v)` moves the key and the
            // value into the map and writes the map (it may grow);
            // `m.remove(k)` only reads the key but writes the map
            // (tombstone + length); `m.get(k)` / `m.contains(k)`
            // only read both.
            if name == "insert" {
                let mark = self.next_loan;
                for arg in args {
                    self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                    self.store_method_args(base, args, mark)?;
                }
                return Ok(());
            }
            if name == "remove" {
                for arg in args {
                    self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                }
                return Ok(());
            }
            if name == "get" || name == "contains" {
                for arg in args {
                    self.check_expr(arg, Ctx::Read, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                return Ok(());
            }
            // v1.2: `m.lock()` is a write use of the mutex (like
            // `push`), and the returned guard holds a mutable loan
            // of the mutex until the guard's last use — a second
            // `lock()` while it is live is a borrow error, and the
            // mutex cannot be moved while locked. The loan is
            // created by `create_borrow`, so it gets the same
            // conflict checks and liveness expiry as a `&mut`
            // borrow; a variable holding a guard is in use to the
            // end of its scope (the IR unlocks a guard at scope end,
            // not at last use — see `pop_scope`).
            if name == "lock" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                    self.create_borrow(&res, true, dest, self.cur_line)?;
                }
                return Ok(());
            }
            // v3.2: `m.try_lock()` is a write use of the mutex
            // exactly like `lock()` (the returned guard holds a
            // mutable loan of the mutex until the guard's last
            // use — conservative: the loan is created even when
            // the `None` arm creates no guard). The IR drops the
            // `Option<MutexGuard>` like any `Option`, unlocking
            // on the `Some` path.
            if name == "try_lock" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                if self.mode == Mode::Check {
                    let res = self.resolve_place(base);
                    self.check_place_intermediates(&res)?;
                    self.check_place_roots(&res.roots, UseKind::Write)?;
                    self.create_borrow(&res, true, dest, self.cur_line)?;
                }
                return Ok(());
            }
            // v1.2: `h.join()` consumes the handle (a move).
            if name == "join" {
                self.check_expr(base, Ctx::Move, Dest::Transient)?;
                return Ok(());
            }
            // v1.3: `tx.send(v)` reads the handle (it stays live
            // for the next send) and moves the value in;
            // `rx.recv()` reads the handle (it stays live for the
            // next `recv`); `tx.clone()` reads the handle. No
            // loans: concurrent sends are the point, and mutual
            // exclusion is the runtime lock's job.
            if name == "send" || name == "try_send" {
                for arg in args {
                    self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                }
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                return Ok(());
            }
            if name == "recv" || name == "clone" || name == "try_recv" {
                self.check_expr(base, Ctx::Read, Dest::Transient)?;
                return Ok(());
            }
            // v1.1: a trait method call — the receiver moves (by
            // value), is read (`&self`), or is written (`&mut
            // self`, like `push`), and the arguments move (like a
            // free function). (Inherent method calls fall through
            // to the read treatment below — a pre-existing v1.0
            // gap; see docs/design/V1.1.md.)
            if let Some((_method, kind, _recv)) =
                self.resolve_trait_call(base, name)
            {
                let mark = self.next_loan;
                for arg in args {
                    self.check_expr(arg, Ctx::Move, Dest::Transient)?;
                }
                match kind {
                    SelfKind::ByValue => {
                        self.check_expr(base, Ctx::Move, Dest::Transient)?;
                    }
                    SelfKind::Ref => {
                        self.check_expr(base, Ctx::Read, Dest::Transient)?;
                    }
                    SelfKind::RefMut => {
                        self.check_expr(base, Ctx::Read, Dest::Transient)?;
                        if self.mode == Mode::Check {
                            let res = self.resolve_place(base);
                            self.check_place_intermediates(&res)?;
                            self.check_place_roots(&res.roots, UseKind::Write)?;
                            self.store_method_args(base, args, mark)?;
                        }
                    }
                }
                if self.mode == Mode::Check
                    && kind != SelfKind::ByValue
                    && contains_ref(&self.call_ty(callee, args))
                {
                    // v4.12.3: the result may borrow from the receiver.
                    let place = self.receiver_place(base);
                    self.check_borrow(
                        &place,
                        kind == SelfKind::RefMut,
                        Dest::Transient,
                    )?;
                }
                return self.store_args(&args.iter().collect::<Vec<_>>(), mark);
            }
        }
        // A non-identifier callee: a `fn`-typed value (struct
        // field, index, immediately-called closure literal) is
        // borrowed and its arguments move; anything else is a
        // method call the type checker rejected, walked as reads.
        let fn_value = matches!(self.expr_ty(callee), Ty::Fn(_, _))
            || matches!(callee, Expr::Closure { .. });
        self.check_expr(callee, Ctx::Read, Dest::Transient)?;
        let mark = self.next_loan;
        for arg in args {
            let ctx = if fn_value { Ctx::Move } else { Ctx::Read };
            self.check_expr(arg, ctx, Dest::Transient)?;
        }
        if fn_value {
            return self.store_args(&args.iter().collect::<Vec<_>>(), mark);
        }
        Ok(())
    }

    fn call_ty(&self, callee: &Expr, args: &[Expr]) -> Ty {
        self.expr_ty(&Expr::Call {
            callee: Box::new(callee.clone()),
            args: args.to_vec(),
        })
    }

    /// v4.12.3: the place a method borrows: what the receiver refers to
    /// when it is a variable holding a reference, the receiver otherwise.
    fn receiver_place(&self, base: &Expr) -> Expr {
        if matches!(base, Expr::Ident(_))
            && matches!(self.expr_ty(base), Ty::Ref { .. })
        {
            return Expr::Unary {
                op: UnOp::Deref,
                expr: Box::new(base.clone()),
            };
        }
        base.clone()
    }

    /// v4.12.3: `v.push(&x)`: the receiver now holds the argument.
    fn store_method_args(
        &mut self,
        base: &Expr,
        args: &[Expr],
        mark: usize,
    ) -> Result<(), BorrowError> {
        if !args.iter().any(|a| contains_ref(&self.expr_ty(a))) {
            return Ok(());
        }
        let origins =
            union_origins(args.iter().map(|a| self.expr_borrow_of(a)));
        let into: Vec<Origin> = self
            .resolve_place(base)
            .roots
            .into_iter()
            .map(|(r, p)| Origin::Local(r, p))
            .collect();
        self.store_into(self.base_var(base), &into, mark, &origins)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser;

    fn borrowcheck_src(src: &str) -> Result<(), BorrowError> {
        let prog = parser::parse(src).unwrap();
        // Expand first: the CLI contract passes the expanded
        // program to the borrow checker (impl method bodies only
        // exist after expansion, and `check_with_info` returns
        // info for the expanded program).
        let prog = crate::expand::expand_program(&prog).unwrap();
        let info = crate::typecheck::check_with_info(&prog).unwrap();
        check(&prog, &info)
    }

    fn borrowcheck_file(path: &str) -> Result<(), BorrowError> {
        let src = std::fs::read_to_string(path).unwrap();
        borrowcheck_src(&src)
    }

    fn assert_borrow_ok(src: &str) {
        if let Err(e) = borrowcheck_src(src) {
            panic!("expected program to borrowcheck, got error: {e}\nsrc:\n{src}");
        }
    }

    fn assert_borrow_err(src: &str, needle: &str) {
        match borrowcheck_src(src) {
            Ok(()) => panic!(
                "expected borrow error containing `{needle}`, but program checked ok\nsrc:\n{src}"
            ),
            Err(e) => assert!(
                e.message.contains(needle),
                "error `{}` did not contain `{needle}`\nsrc:\n{src}",
                e.message
            ),
        }
    }

    // B0c (G-10): a `HashMap` key moves into the map, and the map
    // cannot be mutated while borrowed.
    #[test]
    fn valid_flow_borrowchecks() {
        if let Err(e) = borrowcheck_file("ferra-src/borrowck_cases/valid_flow.fer") {
            panic!("{}", e.message);
        }
    }

    #[test]
    fn hashmap_key_moves_and_mutation_conflicts_with_borrow() {
        assert_borrow_ok(
            r#"
fn main() {
    let mut m: HashMap<String, i32> = HashMap::new();
    m.insert("a", 1);
    let k = String::from("b");
    m.insert(k, 2);
    match m.get("b") {
        Some(v) => println!("{}", v),
        None => println!("none"),
    }
    println!("{}", m.len());
}
"#,
        );
        // Reading through `get` does not move the key.
        assert_borrow_ok(
            r#"
fn main() {
    let mut m: HashMap<String, i32> = HashMap::new();
    m.insert("a", 1);
    let k = String::from("a");
    match m.get(k) {
        Some(v) => println!("{}", v),
        None => println!("none"),
    }
    println!("{}", k);
}
"#,
        );
        assert_borrow_err(
            r#"
fn main() {
    let mut m: HashMap<String, i32> = HashMap::new();
    let k = String::from("a");
    m.insert(k, 1);
    println!("{}", k);
}
"#,
            "moved",
        );
        assert_borrow_err(
            r#"
fn main() {
    let mut m: HashMap<String, i32> = HashMap::new();
    m.insert("a", 1);
    let r = &m;
    m.insert("b", 2);
    println!("{}", r.len());
}
"#,
            "cannot assign to `m` because it is borrowed",
        );
    }

    // ---------- Phase 7 ----------

    #[test]
    fn for_loop_var_over_vec_string_cannot_move() {
        // Moving the loop variable out would leave the Vec owning a
        // moved element (double free on drop).
        assert_borrow_err(
            r#"
fn main() {
    let v = vec![String::from("a"), String::from("b")];
    for s in v {
        let t = s;
        println!("{}", t);
    }
}
"#,
            "cannot move the loop variable `s` out of the `for` loop",
        );
        // Reading it (println!) is fine, and so is iterating over
        // `Copy` elements by value.
        assert_borrow_ok(
            r#"
fn main() {
    let v = vec![String::from("a"), String::from("b")];
    for s in v {
        println!("{}", s);
    }
    let ns = vec![1, 2, 3];
    for n in ns {
        let m = n;
        println!("{}", m);
    }
}
"#,
        );
    }

    #[test]
    fn try_operator_moves_its_operand() {
        // `o?` moves `o` (the IR frees the box on success), so
        // using `o` afterwards is a use-after-move.
        assert_borrow_err(
            r#"
fn f(o: Option<i32>) -> Option<i32> {
    let x = o?;
    let y = o;
    return Some(x);
}
fn main() {}
"#,
            "use of moved value `o`",
        );
        assert_borrow_ok(
            r#"
fn f(o: Option<i32>) -> Option<i32> {
    let x = o?;
    return Some(x);
}
fn main() {}
"#,
        );
    }

    // ---------- positive cases ----------

    #[test]
    fn two_immut_borrows_used_together() {
        assert_borrow_ok(
            r#"
fn main() {
    let x = 5;
    let r1 = &x;
    let r2 = &x;
    println!("{} {}", *r1, *r2);
}
"#,
        );
    }

    #[test]
    fn mut_borrow_after_immut_borrows_end() {
        assert_borrow_ok(
            r#"
fn main() {
    let mut y = 10;
    let a = &y;
    println!("{}", *a);
    let m = &mut y;
    *m += 1;
    println!("{}", y);
}
"#,
        );
    }

    #[test]
    fn unused_borrow_does_not_block_mut_borrow() {
        // Non-lexical liveness: a borrow whose holder is never used ends
        // immediately after its creation statement (verified vs rustc).
        assert_borrow_ok(
            r#"
fn main() {
    let mut x = 5;
    let r = &x;
    let m = &mut x;
    *m = 6;
    println!("{}", x);
}
"#,
        );
        assert_borrow_ok(
            r#"
fn take(s: String) -> String { s }
fn main() {
    let s = String::from("x");
    let _r = &s;
    let t = take(s);
    println!("{}", t);
}
"#,
        );
    }

    #[test]
    fn copy_move_then_reuse() {
        assert_borrow_ok(
            r#"
fn main() {
    let p = 7;
    let q = p;
    println!("{} {}", p, q);
    let b = true;
    let c = b;
    println!("{} {}", b, c);
}
"#,
        );
    }

    #[test]
    fn move_then_reassign() {
        assert_borrow_ok(
            r#"
fn main() {
    let mut s = String::from("a");
    let t = s;
    println!("{}", t);
    s = String::from("b");
    println!("{}", s);
}
"#,
        );
        assert_borrow_ok(
            r#"
fn main() {
    let mut x = 1;
    let mut m = &mut x;
    let m2 = m;
    *m2 = 2;
    m = &mut x;
    *m = 3;
    println!("{}", x);
}
"#,
        );
    }

    #[test]
    fn deref_assign_through_mut() {
        assert_borrow_ok(
            r#"
fn main() {
    let mut x = 5;
    let y = &mut x;
    *y = 1;
    *y += 1;
    println!("{}", x);
}
"#,
        );
    }

    #[test]
    fn reborrow_through_mut_and_shared() {
        // Reborrowing through a `&mut` is allowed; the original is
        // frozen while the reborrow is live, then usable again.
        assert_borrow_ok(
            r#"
fn main() {
    let mut x = 5;
    let m = &mut x;
    let r = &*m;
    println!("{}", *r);
    *m = 6;
    println!("{}", x);
}
"#,
        );
        // Reborrowing through a shared `&` does not freeze it at all
        // (verified vs rustc).
        assert_borrow_ok(
            r#"
fn main() {
    let x = 5;
    let r = &x;
    let r2 = &*r;
    let r3 = r;
    println!("{} {} {}", *r, *r2, *r3);
}
"#,
        );
    }

    #[test]
    fn return_ref_to_param() {
        assert_borrow_ok(
            r#"
fn first(p: &i32) -> &i32 {
    p
}
fn get(p: &i32) -> &i32 {
    let r = p;
    r
}
fn main() {
    let x = 5;
    println!("{}", *first(&x));
    println!("{}", *get(&x));
}
"#,
        );
    }

    #[test]
    fn borrow_used_in_one_if_branch_only() {
        // A borrow used in one branch does not block a conflicting
        // borrow in the other branch (verified vs rustc).
        assert_borrow_ok(
            r#"
fn main() {
    let mut x = 5;
    let m = &mut x;
    if true {
        *m = 1;
    } else {
        let m2 = &mut x;
        *m2 = 2;
    }
    println!("{}", x);
}
"#,
        );
    }

    #[test]
    fn borrow_in_loop_then_mut_after_loop() {
        assert_borrow_ok(
            r#"
fn main() {
    let mut x = 5;
    let r = &x;
    loop {
        println!("{}", *r);
        break;
    }
    let m = &mut x;
    *m = 6;
    println!("{}", x);
}
"#,
        );
    }

    #[test]
    fn shadowed_borrow_still_valid() {
        assert_borrow_ok(
            r#"
fn main() {
    let x = 5;
    let r = &x;
    let x = 6;
    println!("{} {}", *r, x);
}
"#,
        );
    }

    #[test]
    fn disjoint_struct_fields() {
        assert_borrow_ok(
            r#"
struct P { x: i32, y: i32 }
fn main() {
    let mut p = P { x: 1, y: 2 };
    let rx = &p.x;
    let my = &mut p.y;
    *my = 3;
    println!("{} {}", *rx, p.y);
}
"#,
        );
    }

    #[test]
    fn match_binding_of_copy_is_fine() {
        assert_borrow_ok(
            r#"
fn main() {
    let s: Option<i32> = Some(3);
    match s {
        Some(v) => println!("{}", v),
        None => println!("none"),
    }
    println!("{}", s);
}
"#,
        );
    }

    // ---------- negative cases ----------

    // Phase 5b: Vec/slice ownership.
    #[test]
    fn vec_use_after_move() {
        assert_borrow_err(
            r#"
fn main() {
    let v = vec![1, 2];
    let w = v;
    println!("{}", v[0]);
}
"#,
            "use of moved value `v`",
        );
    }

    #[test]
    fn push_while_borrowed() {
        // `push` may realloc, so it conflicts with any live borrow.
        assert_borrow_err(
            r#"
fn main() {
    let mut v = vec![1, 2];
    let s = &v;
    v.push(3);
    println!("{}", s[0]);
}
"#,
            "cannot assign to `v` because it is borrowed",
        );
        assert_borrow_err(
            r#"
fn main() {
    let mut v = vec![1, 2];
    let s = &v[0..1];
    v.push(3);
    println!("{}", s[0]);
}
"#,
            "cannot assign to `v` because it is borrowed",
        );
        // ...but after the borrow ends, pushing is fine.
        assert_borrow_ok(
            r#"
fn main() {
    let mut v = vec![1, 2];
    let s = &v;
    println!("{}", s[0]);
    v.push(3);
    println!("{}", v.len());
}
"#,
        );
    }

    #[test]
    fn slice_is_move_not_copy() {
        // Phase 5b: a slice is Move, so using it after it was moved
        // into another variable (or a call) is an error — the box has
        // exactly one owner.
        assert_borrow_err(
            r#"
fn sum(s: &[i32]) -> i32 { s[0] }
fn main() {
    let v = vec![1, 2];
    let s = &v;
    let t = s;
    println!("{}", s[0]);
}
"#,
            "use of moved value `s`",
        );
        assert_borrow_err(
            r#"
fn sum(s: &[i32]) -> i32 { s[0] }
fn main() {
    let v = vec![1, 2];
    let s = &v;
    println!("{}", sum(s));
    println!("{}", s[0]);
}
"#,
            "use of moved value `s`",
        );
    }

    #[test]
    fn cannot_return_slice_of_owned_vec() {
        // The Vec's buffer is freed when the function returns, so a
        // slice into it would dangle.
        assert_borrow_err(
            r#"
fn first(v: Vec<i32>) -> &[i32] { &v }
fn main() {}
"#,
            "cannot return a reference into `v`",
        );
        // Returning a slice borrowed from a slice parameter is fine:
        // its data is owned by the caller.
        assert_borrow_ok(
            r#"
fn id(s: &[i32]) -> &[i32] { s }
fn main() {
    let v = vec![1, 2];
    println!("{}", id(&v)[0]);
}
"#,
        );
    }

    #[test]
    fn for_over_vec_moves_it() {
        assert_borrow_err(
            r#"
fn main() {
    let v = vec![1, 2];
    for x in v {
        println!("{}", x);
    }
    println!("{}", v.len());
}
"#,
            "use of moved value `v`",
        );
        // Pushing inside `for x in &v` conflicts with the borrow.
        assert_borrow_err(
            r#"
fn main() {
    let mut v = vec![1, 2];
    for x in &v {
        v.push(3);
        println!("{}", x);
    }
}
"#,
            "cannot assign to `v` because it is borrowed",
        );
    }

    #[test]
    fn use_after_move() {
        assert_borrow_err(
            r#"
fn main() {
    let s = String::from("hi");
    let t = s;
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
        assert_borrow_err(
            r#"
fn take(s: String) {}
fn main() {
    let s = String::from("hi");
    take(s);
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
        assert_borrow_err(
            r#"
fn id(s: String) -> String { s }
fn main() {
    let s = String::from("hi");
    let t = id(s);
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
    }

    #[test]
    fn move_in_one_branch_does_not_poison_the_other() {
        // v1.1 (DOGFOOD item 1): a move in one `if`/`match` branch
        // does not poison a use in the other branch — only one
        // branch ever executes.
        assert_borrow_ok(
            r#"
fn take(s: String) {}
fn main() {
    let args = std::env::args();
    let s = String::from("hi");
    if args.len() > 1 {
        take(s);
    } else {
        println!("{}", s);
    }
}
"#,
        );
        assert_borrow_ok(
            r#"
fn take(s: String) {}
fn main() {
    let s = String::from("hi");
    let o: Option<i32> = Some(1);
    match o {
        Some(_) => take(s),
        None => println!("{}", s),
    }
}
"#,
        );
        // ... but a use AFTER the branch still errors: the value
        // may have been moved (maybe-moved counts as moved).
        assert_borrow_err(
            r#"
fn take(s: String) {}
fn main() {
    let s = String::from("hi");
    if true { take(s); }
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
        assert_borrow_err(
            r#"
fn take(s: String) {}
fn main() {
    let s = String::from("hi");
    if true { take(s); } else { take(s); }
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
        assert_borrow_err(
            r#"
fn take(s: String) {}
fn main() {
    let s = String::from("hi");
    let o: Option<i32> = Some(1);
    match o {
        Some(_) => take(s),
        None => take(s),
    }
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
    }

    #[test]
    fn trait_calls_move_and_borrow_v11() {
        // v1.1: a by-value trait method moves its receiver (a
        // later use errors), a `&self` method only reads it, and a
        // `&mut self` method conflicts with a live borrow.
        assert_borrow_err(
            r#"
trait Take { fn take(self) -> i32; }
struct P { x: i32 }
impl Take for P { fn take(self) -> i32 { return self.x; } }
fn main() {
    let p = P { x: 1 };
    let n = p.take();
    println!("{}", p.x);
}
"#,
            "use of moved value `p`",
        );
        assert_borrow_ok(
            r#"
trait Show { fn show(&self) -> String; }
struct P { x: i32 }
impl Show for P { fn show(&self) -> String { return self.x.to_string(); } }
fn main() {
    let p = P { x: 1 };
    println!("{}", p.show());
    println!("{}", p.x);
}
"#,
        );
        assert_borrow_err(
            r#"
trait Bump { fn bump(&mut self); }
struct P { x: i32 }
impl Bump for P { fn bump(&mut self) { self.x += 1; } }
fn main() {
    let mut p = P { x: 1 };
    let r = &p;
    p.bump();
    println!("{}", r.x);
}
"#,
            "borrow",
        );
        // A by-value trait method on a type parameter moves the
        // argument too (resolved through the bound).
        assert_borrow_err(
            r#"
trait Take { fn take(self) -> i32; }
fn use_it<T: Take>(x: T) -> i32 {
    let n = x.take();
    return x.take();
}
fn main() {}
"#,
            "use of moved value `x`",
        );
    }

    #[test]
    fn double_mut_borrow() {
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let m1 = &mut x;
    let m2 = &mut x;
    println!("{}", *m1);
}
"#,
            "cannot borrow `x` as mutable more than once at a time",
        );
    }

    #[test]
    fn mut_and_immut_borrows_conflict() {
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let r = &x;
    let m = &mut x;
    println!("{}", *r);
}
"#,
            "cannot borrow `x` as mutable because it is also borrowed as immutable",
        );
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let m = &mut x;
    let r = &x;
    println!("{}", *m);
}
"#,
            "cannot borrow `x` as immutable because it is also borrowed as mutable",
        );
    }

    #[test]
    fn dangling_return() {
        assert_borrow_err(
            r#"
fn f() -> &i32 {
    let x = 5;
    &x
}
"#,
            "cannot return a reference to local variable `x`",
        );
        assert_borrow_err(
            r#"
fn f() -> &i32 {
    let x = 5;
    return &x;
}
"#,
            "cannot return a reference to local variable `x`",
        );
        assert_borrow_err(
            r#"
fn f() -> &i32 {
    let x = 5;
    let r = &x;
    r
}
"#,
            "cannot return a reference to local variable `x`",
        );
    }

    #[test]
    fn borrow_outlives_owner() {
        assert_borrow_err(
            r#"
fn main() {
    let mut r: &i32;
    {
        let x = 5;
        r = &x;
    }
    println!("{}", *r);
}
"#,
            "borrowed value `x` does not live long enough",
        );
        assert_borrow_err(
            r#"
fn main() {
    let r = { let x = 5; &x };
    println!("{}", *r);
}
"#,
            "borrowed value `x` does not live long enough",
        );
    }

    #[test]
    fn move_out_of_borrowed_content() {
        assert_borrow_err(
            r#"
fn main() {
    let s = String::from("hi");
    let r = &s;
    let t = *r;
    println!("{}", t);
}
"#,
            "cannot move out of borrowed content",
        );
        assert_borrow_err(
            r#"
fn main() {
    let v = vec![String::from("a")];
    let t = v[0];
    println!("{}", t);
}
"#,
            "cannot move out of index of `v`",
        );
        assert_borrow_err(
            r#"
struct S { name: String }
fn main() {
    let s = S { name: String::from("x") };
    let r = &s;
    let t = r.name;
    println!("{}", t);
}
"#,
            "cannot move out of borrowed content",
        );
    }

    #[test]
    fn move_while_borrowed() {
        assert_borrow_err(
            r#"
fn main() {
    let s = String::from("hi");
    let r = &s;
    let t = s;
    println!("{}", *r);
}
"#,
            "cannot move out of `s` because it is borrowed",
        );
    }

    #[test]
    fn assign_while_borrowed() {
        assert_borrow_err(
            r#"
fn main() {
    let mut s = String::from("hi");
    let r = &s;
    s = String::from("bye");
    println!("{}", *r);
}
"#,
            "cannot assign to `s` because it is borrowed",
        );
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let m = &mut x;
    x = 6;
    *m = 7;
}
"#,
            "cannot assign to `x` because it is borrowed",
        );
    }

    #[test]
    fn use_while_mut_borrowed() {
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let m = &mut x;
    println!("{}", x);
    *m = 6;
}
"#,
            "cannot use `x` because it is mutably borrowed",
        );
    }

    #[test]
    fn borrow_of_moved_value() {
        assert_borrow_err(
            r#"
fn main() {
    let s = String::from("hi");
    let t = s;
    let r = &s;
    println!("{}", *r);
}
"#,
            "borrow of moved value `s`",
        );
    }

    #[test]
    fn move_in_loop_body() {
        // A use inside a loop body may run again on the next iteration,
        // so it blocks a conflicting borrow created later in the body.
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let r = &x;
    loop {
        println!("{}", *r);
        let m = &mut x;
        break;
    }
}
"#,
            "cannot borrow `x` as mutable because it is also borrowed as immutable",
        );
    }

    #[test]
    fn reborrow_freezes_mut_ref() {
        assert_borrow_err(
            r#"
fn main() {
    let mut x = 5;
    let m = &mut x;
    let r = &mut *m;
    let m2 = m;
    println!("{}", *r);
}
"#,
            "cannot move out of `m` because it is borrowed",
        );
    }

    #[test]
    fn store_temporary_borrow() {
        assert_borrow_err(
            r#"
fn main() {
    let r = &String::from("hi");
    println!("{}", r);
}
"#,
            "cannot store a reference to a temporary value",
        );
        assert_borrow_err(
            r#"
fn f() -> &String {
    return &String::from("hi");
}
"#,
            "cannot return a reference to a temporary value",
        );
    }

    #[test]
    fn move_out_of_match_scrutinee() {
        assert_borrow_err(
            r#"
fn main() {
    let s: Option<String> = Some(String::from("x"));
    match s {
        Some(v) => println!("{}", v),
        None => println!("none"),
    }
    println!("{}", s);
}
"#,
            "use of moved value `s`",
        );
    }

    // ---------- fixtures ----------

    #[test]
    fn fixture_ownership_positive() {
        assert!(borrowcheck_file("tests/ownership.fer").is_ok());
        assert!(borrowcheck_file("tests/fib.fer").is_ok());
        assert!(borrowcheck_file("tests/fizzbuzz.fer").is_ok());
        assert!(borrowcheck_file("examples/hello.fer").is_ok());
        assert!(borrowcheck_file("tests/assign.fer").is_ok());
        assert!(borrowcheck_file("tests/structs.fer").is_ok());
    }

    #[test]
    fn call_arguments_reborrow() {
        assert_borrow_ok(
            r#"
fn add(v: &mut Vec<i64>) { v.push(1); }
fn size(v: &Vec<i64>) -> i32 { return v.len(); }
fn run(v: &mut Vec<i64>) -> i32 { add(v); add(v); let n = size(v); add(v); return n; }
"#,
        );
        // Two `&mut` arguments from the same variable still alias.
        assert_borrow_err(
            r#"
fn two(a: &mut Vec<i64>, b: &mut Vec<i64>) { a.push(1); }
fn run(v: &mut Vec<i64>) { two(v, v); }
"#,
            "cannot borrow `v` as mutable more than once",
        );
        // An element loan taken through the reference blocks the call,
        // with the reborrow written by hand too (4.11 accepted that).
        assert_borrow_err(
            r#"
fn add(v: &mut Vec<i64>) { v.push(1); }
fn run(v: &mut Vec<i64>) { let r = &v[0]; add(&mut *v); println!("{}", *r); }
"#,
            "borrowed as immutable",
        );
        // A result that holds a reference keeps the argument moved.
        assert_borrow_err(
            r#"
fn pick(v: &mut Vec<i64>) -> &mut Vec<i64> { return v; }
fn run(v: &mut Vec<i64>) { let a = pick(v); let b = pick(v); a.push(1); b.push(1); }
"#,
            "use of moved value `v`",
        );
    }

    #[test]
    fn copy_while_shared_borrowed() {
        assert_borrow_ok("fn main() { let x = 7; let r = &x; let y = x; println!(\"{} {}\", y, *r); }");
        assert_borrow_err(
            "fn main() { let mut x = 7; let r = &mut x; let y = x; *r = 8; println!(\"{}\", y); }",
            "because it is mutably borrowed",
        );
    }

    #[test]
    fn fixture_ownership_errors() {
        for (path, needle) in [
            ("tests/ownership_errors/use_after_move.fer", "use of moved value `s`"),
            ("tests/ownership_errors/use_after_move_call.fer", "use of moved value `s`"),
            ("tests/ownership_errors/double_mut_borrow.fer", "cannot borrow `x` as mutable more than once"),
            ("tests/ownership_errors/mut_and_immut.fer", "cannot borrow `x` as mutable because it is also borrowed as immutable"),
            ("tests/ownership_errors/immut_and_mut.fer", "cannot borrow `x` as immutable because it is also borrowed as mutable"),
            ("tests/ownership_errors/dangling_return.fer", "cannot return a reference to local variable `x`"),
            ("tests/ownership_errors/dangling_return_stmt.fer", "cannot return a reference to local variable `x`"),
            ("tests/ownership_errors/return_borrow_of_local.fer", "cannot return a reference to local variable `x`"),
            ("tests/ownership_errors/borrow_outlives_owner.fer", "borrowed value `x` does not live long enough"),
            ("tests/ownership_errors/move_out_of_borrow.fer", "cannot move out of borrowed content"),
            ("tests/ownership_errors/move_while_borrowed.fer", "cannot move out of `s` because it is borrowed"),
            ("tests/ownership_errors/assign_while_borrowed.fer", "cannot assign to `s` because it is borrowed"),
            ("tests/ownership_errors/use_while_mut_borrowed.fer", "cannot use `x` because it is mutably borrowed"),
            ("tests/ownership_errors/borrow_of_moved.fer", "borrow of moved value `s`"),
            ("tests/ownership_errors/move_out_of_index.fer", "cannot move out of index of `v`"),
            ("tests/ownership_errors/move_in_loop.fer", "cannot borrow `x` as mutable because it is also borrowed as immutable"),
            ("tests/ownership_errors/store_temporary_borrow.fer", "cannot store a reference to a temporary value"),
            ("tests/ownership_errors/push_while_borrowed.fer", "cannot assign to `v` because it is borrowed"),
            ("tests/ownership_errors/vec_use_after_move.fer", "use of moved value `v`"),
            ("tests/ownership_errors/slice_use_after_move.fer", "use of moved value `s`"),
            ("tests/ownership_errors/return_slice_of_vec.fer", "cannot return a reference into `v`"),
            ("tests/ownership_errors/index_loan_through_ref.fer", "cannot borrow `v` as mutable because it is also borrowed as immutable"),
            ("ferra-src/borrowck_cases/err_nested_block_push.fer", "cannot assign to `x` because it is borrowed"),
            ("ferra-src/borrowck_cases/err_nested_block_assign.fer", "cannot assign to `x` because it is borrowed"),
            ("ferra-src/borrowck_cases/err_match_ref_push.fer", "cannot assign to `w` because it is borrowed"),
            ("ferra-src/borrowck_cases/err_two_mut_args.fer", "cannot borrow `x` as mutable more than once"),
            ("ferra-src/borrowck_cases/err_guard_two_locks.fer", "cannot use `m` because it is mutably borrowed"),
            ("ferra-src/borrowck_cases/err_result_borrows.fer", "cannot borrow `v` as mutable because it is also borrowed as immutable"),
            ("ferra-src/borrowck_cases/err_arg_stored_in_arg.fer", "cannot assign to `x` because it is borrowed"),
            ("ferra-src/borrowck_cases/err_arg_stored_outlives.fer", "borrowed value `x` does not live long enough"),
            ("ferra-src/borrowck_cases/err_generic_ret_ref.fer", "cannot assign to `x` because it is borrowed"),
            ("ferra-src/borrowck_cases/err_trait_ret_ref.fer", "cannot assign to `h.v` because it is borrowed"),
            ("ferra-src/borrowck_cases/err_loop_carried_ref.fer", "cannot assign to `x` because it is borrowed"),
        ] {
            match borrowcheck_file(path) {
                Ok(()) => panic!("{path} should fail to borrowcheck"),
                Err(e) => assert!(
                    e.message.contains(needle),
                    "{path}: error `{}` did not contain `{needle}`",
                    e.message
                ),
            }
        }
    }
}
