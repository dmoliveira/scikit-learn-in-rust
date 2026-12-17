import BranchLayout
import MemberOrder
import OutputColumns
import ParameterTable

namespace CallbackBuffers

open ParameterTable (Field capture advance)
open CrossFit (extend chainWrites)

-- A view lists physical cell addresses, including repeated or strided
-- ones. A single changed bit suffices to witness an unsafe delayed read.
theorem borrow_iff (view writes : List Nat) :
    (∀ before after : Nat → Bool, (∀ i, i ∉ writes → after i = before i) →
      view.map after = view.map before) ↔ ∀ i ∈ view, i ∉ writes := by
  constructor
  · intro safe i present changed
    have eq := safe (fun _ => false) (fun j => decide (j = i)) (by
      intro j untouched
      exact decide_eq_false (fun same => untouched (same ▸ changed)))
    have := List.map_inj_left.mp eq i present
    simp at this
  · intro apart before after unchanged
    exact List.map_congr_left fun i seen => unchanged i (apart i seen)

variable {X S A B : Type}

-- X is the logical batch (possibly including targets and weights).
-- S is shared scratch or other state surviving the call. A callback can
-- change either and can return a view of either. Model sequential calls,
-- or calls synchronized through the read of each result.
abbrev Call (X S A : Type) := Field (X × S) A

def reset (x : X) (q : Call X S A) : Call X S A :=
  {q with move := fun current => q.move (x, current.2)}

def result (x : X) (s : S) (q : Call X S A) := q.view (q.move (x, s))

def scratch (x : X) (s : S) (calls : List (Call X S A)) :=
  ((calls.map (reset x)).foldl advance (x, s)).2

def saved (x : X) (s : S) (calls : List (Call X S A)) :=
  (capture (calls.map (reset x)) (x, s)).1.map Prod.snd

variable {calls : List (Call X S A)} {i : Nat} {q : Call X S A}

theorem saved_count (x : X) (s : S) (calls : List (Call X S A)) :
    (saved x s calls).length = calls.length := by
  have count := congrArg List.length (ParameterTable.capture_order
    (calls.map (reset x)) (x, s)).1
  simpa [saved] using count

-- No purity assumption. The result can depend on all prior scratch
-- updates, but it sees the original input, and no later call can change it.
theorem immediate_read (x : X) (s : S) (atCall : calls[i]? = some q) :
    (saved x s calls)[i]? = some (result x (scratch x s (calls.take i)) q) := by
  have hit : (calls.map (reset x))[i]? = some (reset x q) := by simp [atCall]
  rw [saved, List.getElem?_map, ParameterTable.capture_at _ _ _ _ hit, ← List.map_take]
  rfl

theorem saved_prefix (x : X) (s : S) (before after : List (Call X S A)) :
    (saved x s (before ++ after)).take before.length = saved x s before := by
  apply List.ext_getElem?
  intro i
  by_cases hi : i < before.length
  · have hit := List.getElem?_eq_getElem hi
    rw [List.getElem?_take, ite_eq_left hi,
      immediate_read x s (show (before ++ after)[i]? = some before[i] by
        rwa [List.getElem?_append_left hi]), immediate_read x s hit,
      List.take_append_of_le_length (Nat.le_of_lt hi)]
  · simp [List.getElem?_take, hi, List.getElem?_eq_none_iff.mpr
      (show (saved x s before).length ≤ i by rw [saved_count]; omega)]

-- The additional premise needed for comparison to independent fits.
-- A callback may still edit its input and reuse a shared output buffer.
def Stable (x : X) (calls : List (Call X S A)) :=
  ∀ q ∈ calls, ∀ a b, result x a q = result x b q

theorem independent_calls (x : X) (s : S) (stable : Stable x calls) :
    saved x s calls = calls.map (result x s) := by
  apply List.ext_getElem?
  intro i
  rw [List.getElem?_map]
  cases hit : calls[i]? with
  | none =>
    apply List.getElem?_eq_none_iff.mpr
    rw [saved_count]
    exact List.getElem?_eq_none_iff.mp hit
  | some q =>
    rw [immediate_read x s hit, stable q (List.mem_of_getElem? hit) _ s]
    rfl

-- Tag each call at submission, then run and save in any completion
-- order. Under Stable, even the first reported error agrees with
-- independent calls in submission order. Overlapping scratch writes
-- during a read would fall outside this model.
theorem scheduled_calls {calls : List (Call X S (Except B A))} (x : X) (s : S)
    (stable : Stable x calls) (schedule : List (Call X S (Except B A) × Nat))
    (perm : calls.zipIdx.Perm schedule) :
    let done := (saved x s (schedule.map Prod.fst)).zip (schedule.map Prod.snd)
    MemberOrder.gather done 0 calls.length = some (MemberOrder.serial (calls.map (result x s))) := by
  have order := perm.map Prod.fst
  rw [List.zipIdx_map_fst] at order
  have run := independent_calls x s (calls := schedule.map Prod.fst)
    (fun q h => stable q (order.mem_iff.mpr h))
  have paired : (calls.map (result x s)).zipIdx.Perm
      ((saved x s (schedule.map Prod.fst)).zip (schedule.map Prod.snd)) := by
    rw [List.zipIdx_map, run]
    apply (perm.map (Prod.map (result x s) id)).trans
    apply List.Perm.of_eq
    apply List.zip_of_prod <;> simp only [List.map_map] <;> rfl
  simpa only [List.length_map] using MemberOrder.ordered_results _ _ paired

-- A checked column_stack recovers the value at response time, including
-- when the very next predictor overwrites that same physical cell.
theorem captured_entry {calls : List (Call X S (List A))} {q : Call X S (List A)}
    (x : X) (s : S) {n r : Nat} {fill : A} {out : List (List A)}
    (ok : OutputColumns.assemble n fill (saved x s calls) = some out)
    (row : r < n) (hit : calls[i]? = some q) :
    (out[r]?.bind fun ys => ys[i]?) = (result x (scratch x s (calls.take i)) q)[r]? :=
  OutputColumns.output_entry ok row (immediate_read x s hit)

-- One response block per member for a fixed row. This also permits
-- weighted branches, zero-width blocks and nontrivial fitted boundaries.
theorem captured_slice {calls : List (Call X S (List A))} {q : Call X S (List A)}
    (x : X) (s : S) {widths : List Nat}
    (shape : BranchLayout.widths (saved x s calls) = widths) (hit : calls[i]? = some q) :
    BranchLayout.portion widths i (saved x s calls).flatten =
      result x (scratch x s (calls.take i)) q :=
  BranchLayout.fitted_slice shape (immediate_read x s hit)

theorem private_stack {calls : List (Call X S (List A))} (x : X) (s : S)
    (stable : Stable x calls) (row : X → List A) (pass : Bool) :
    let blocks := calls.map (result x s)
    let features := MemberOrder.columns (saved x s calls) (row x) pass
    features = MemberOrder.columns blocks (row x) pass ∧
    ∀ j, features[(blocks.map List.length).sum + j]? = if pass then (row x)[j]? else none := by
  rw [independent_calls x s stable]
  exact ⟨rfl, MemberOrder.input_tail _ _ _⟩

-- The feedback workspace has k-1 columns. Model a single row; A can
-- also be an entire column. The initial contents are arbitrary. Each
-- design is rebuilt from the original features and the written prefix.
def design (x : List A) (buf : Nat → A) (step : Nat) :=
  x ++ (List.range step).map buf

def write (buf : Nat → A) (step : Nat) (v : A) (i : Nat) :=
  if i = step then v else buf i

theorem extend_history (x : List A) (buf : Nat → A) (step : Nat) (v : A) :
    design x (write buf step v) (step + 1) = design x buf step ++ [v] := by
  have past : (List.range step).map (write buf step v) = (List.range step).map buf :=
    List.map_congr_left fun _ hi => ite_eq_right (Nat.ne_of_lt (List.mem_range.mp hi))
  simp [design, List.range_succ, past, write]

-- feed is the logical training feature or query response computed on
-- the private design. It need not be the value returned to the caller.
def history (order : List Nat) (x : List A) (feed : Nat → List A → A) (init : Nat → A) :
    Nat → Nat → A
  | 0 => init
  | step+1 =>
    let buf := history order x feed init step
    if enough : step + 1 < order.length then
      write buf step (feed (order[step]'(by omega)) (design x buf step))
    else buf

variable {order : List Nat} {step j : Nat}

theorem history_bounds (x : List A) (feed : Nat → List A → A) (init : Nat → A)
    (untouched : step ≤ i ∨ order.length ≤ i + 1) :
    history order x feed init step i = init i := by
  induction step with
  | zero => rfl
  | succ k ih =>
    rw [history]
    split
    · rw [write, ite_eq_right (by omega)]
      exact ih (by omega)
    · exact ih (by omega)

theorem rebuilt_design (x : List A) (feed : Nat → List A → A) (init : Nat → A)
    (active : step < order.length) :
    design x (history order x feed init step) step =
      (order.take step).foldl (extend feed) x := by
  induction step with
  | zero => simp [design]
  | succ k ih =>
    have valid : k < order.length := by omega
    rw [history, dite_eq_left active, extend_history, ih valid,
      List.take_succ_eq_append_getElem valid, List.foldl_append]
    rfl

-- Precisely the earlier feedback is visible. Even the uninitialized
-- workspace at step zero cannot influence a later step's design.
theorem history_cell (x : List A) (feed : Nat → List A → A) (init : Nat → A)
    (active : step < order.length) (prior : i < step) :
    history order x feed init step i =
      feed (order[i]'(by omega)) ((order.take i).foldl (extend feed) x) := by
  induction step with
  | zero => omega
  | succ k ih =>
    rw [history, dite_eq_left active, write]
    split
    · subst i
      rw [rebuilt_design x feed init (by omega : k < order.length)]
    · exact ih (by omega) (by omega)

-- Relate the actual step index to the single readout at its original
-- target ID. This includes the last step, which has no feedback slot.
theorem history_readout (x : List A) (feed : Nat → List A → A) (init : Nat → A)
    (report : Nat → Nat → List A → B) (perm : order.Perm (List.range order.length))
    (hit : order[step]? = some j) :
    chainWrites feed report j order 0 x =
      [report step j (design x (history order x feed init step) step)] := by
  have active := (List.getElem?_eq_some_iff.mp hit).choose
  have bound := List.mem_range.mp (perm.subset (List.mem_of_getElem? hit))
  obtain ⟨before, after, eq, _, _, _, readout⟩ :=
    CrossFit.chain_prefix (β := B) _ _ _ perm bound x feed
  have index : step = before.length := by
    apply (List.Nodup.getElem?_inj active (perm.symm.nodup List.nodup_range)).mp
    rw [hit, eq, List.getElem?_append_right (Nat.le_refl _)]
    simp
  rw [rebuilt_design x feed init active, index, readout report, eq, List.take_left]

end CallbackBuffers
