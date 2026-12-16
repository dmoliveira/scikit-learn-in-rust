import Streaming

namespace Pending

-- The `changes` command has one open question. Treat feature calculation
-- and gap detection as inputs. Only equality of finite levels matters.
structure Reading (X : Type) where
  features : X
  level : Nat
  measured : Option Int
  issued : Option Int
  gap : Bool

inductive Status where
  | gap
  | nonpositive
  | answer (changed : Bool)
  deriving DecidableEq

def Status.label : Status → Option Bool
  | .answer y => some y
  | _ => none

variable {M X P S : Type}

def resolve (prev next : Reading X) : Status :=
  if next.gap then .gap
  else if next.measured.any (fun t => prev.issued.any (fun i => decide (t ≤ i))) then
    .nonpositive
  else .answer (decide (next.level ≠ prev.level))

-- A gap wins even when the clocks would also disqualify the issue.
-- With an absent clock there is no lead test.
theorem answered_pair (prev next : Reading X) (y : Bool) :
    (resolve prev next).label = some y ↔
      next.gap = false ∧
      (∀ t i, next.measured = some t → prev.issued = some i → i < t) ∧
      y = decide (next.level ≠ prev.level) := by
  cases hg : next.gap <;> cases ht : next.measured <;> cases hi : prev.issued <;>
    simp [resolve, hg, ht, hi, Status.label, eq_comm] <;> grind

-- In the full history, pair each previous feature vector with the
-- immediately following observation. Never bridge a skipped question.
def events (first : Reading X) (rows : List (Reading X)) :=
  List.zipWith (fun a b => (a.features, resolve a b)) (first :: rows) rows

def examples (es : List (X × Status)) :=
  es.filterMap fun (x, status) => status.label.map (x, ·)

-- The loader retains total and post-cutoff skip counts, not the events.
-- k is the number of issues before the cutoff, possibly past the end.
theorem answers_before (es : List (X × Status)) (k : Nat) :
    let skipped := fun s => (es.map Prod.snd).count s - ((es.drop k).map Prod.snd).count s
    (examples (es.take k)).length =
      min k es.length - skipped .gap - skipped .nonpositive := by
  have partition (xs : List (X × Status)) :
      (examples xs).length + (xs.map Prod.snd).count .gap +
        (xs.map Prod.snd).count .nonpositive = xs.length := by
    induction xs with
    | nil => rfl
    | cons e xs ih =>
      obtain ⟨x, s⟩ := e
      cases s <;> simp [examples, Status.label] at * <;> omega
  have split (s : Status) : (es.map Prod.snd).count s =
      ((es.take k).map Prod.snd).count s + ((es.drop k).map Prod.snd).count s := by
    rw [← List.count_append, ← List.map_append, List.take_append_drop]
  have h := partition (es.take k)
  rw [List.length_take] at h
  dsimp only
  rw [split .gap, split .nonpositive]
  omega

def push (bits : BitVec 32) (y : Bool) : BitVec 32 :=
  (bits <<< 1) ||| (if y then 1#32 else 0#32)

-- No bit for a skipped question. In particular, a repeat is an actual
-- zero bit, distinct from leaving the previous answer in place.
theorem recent_bits (ys : List Bool) (i : Nat) (inside : i < 32) :
    (ys.foldl push 0#32).getLsbD i = ys.reverse[i]?.getD false := by
  rw [List.foldl_eq_foldr_reverse]
  generalize ys.reverse = newest
  induction newest generalizing i with
  | nil => simp
  | cons y tail ih =>
    cases i with
    | zero => cases y <;> simp [push]
    | succ i =>
      have smaller : i < 32 := by omega
      cases y <;> simpa [push, inside, smaller] using ih i smaller

-- If anything scored, the last answer is in the scored suffix. Otherwise
-- use all training answers. A repeat contributes to total minus changes.
def matchesFlag (ys : List Bool) (k : Nat) (changed : Bool) :=
  let scored := ys.drop k
  let pool := if scored = [] then ys else scored
  if changed then pool.count true else pool.length - pool.count true

private theorem final_answer (xs : List Bool) (y : Bool) (k : Nat) :
    0 < matchesFlag (xs ++ [y]) k y ∧ ((xs ++ [y]).foldl push 0#32).getLsbD 0 = y := by
  refine ⟨?_, by rw [recent_bits _ _ (by decide)]; simp⟩
  let ys := xs ++ [y]
  let pool := if ys.drop k = [] then ys else ys.drop k
  have last : pool.getLast? = some y := by
    have endAt : ys.getLast? = some y := List.getLast?_concat
    by_cases h : ys.length ≤ k <;> simp [pool, List.getLast?_drop, List.drop_eq_nil_iff, h, endAt]
  have mem := List.mem_of_getLast? last
  change 0 < if y then pool.count true else pool.length - pool.count true
  cases y with
  | true => exact List.count_pos_iff.mpr mem
  | false =>
    have ne : pool.count true ≠ pool.length := by
      intro eq
      exact Bool.noConfusion (List.count_eq_length.mp eq false mem)
    exact Nat.sub_pos_of_lt (Nat.lt_of_le_of_ne List.count_le_length ne)

-- `earlier` is empty if the last resolved issue precedes the cutoff,
-- otherwise it contains the pre-cutoff events. A skip from that earlier
-- group cannot explain the new input. Nonpositive lead still permits a
-- changed level; only gaps reset the change feature unconditionally.
theorem pending_input (earlier group : List (X × Status)) (prev next : Reading X) (k : Nat) :
    let changed := !next.gap && decide (next.level ≠ prev.level)
    let sameSide := group ++ [(prev.features, resolve prev next)]
    let ys := (examples (earlier ++ sameSide)).map Prod.snd
    .nonpositive ∈ sameSide.map Prod.snd ∨
      (.gap ∈ sameSide.map Prod.snd ∧ changed = false) ∨
      ((examples earlier).length < ys.length ∧ 0 < matchesFlag ys k changed ∧
        (ys.foldl push 0#32).getLsbD 0 = changed) := by
  by_cases gap : next.gap
  · exact .inr (.inl (by simp [gap, resolve]))
  by_cases late : next.measured.any (fun t => prev.issued.any (fun i => decide (t ≤ i)))
  · exact .inl (by simp [gap, late, resolve])
  refine .inr (.inr ⟨?_, ?_⟩)
  · simp [examples, resolve, gap, late, Status.label]
  · simpa [examples, resolve, gap, late, Status.label] using
      final_answer ((examples (earlier ++ group)).map Prod.snd) (decide (next.level ≠ prev.level)) k

-- A successful deterministic prediction, update and score fold. Choosing
-- lists as the accumulators records the complete ordered inputs to each.
structure Policy (M X P S : Type) where
  predict : M → X → P
  train : M → X → Bool → M
  record : S → P → Bool → S
  warm : Nat
  first : Nat

structure State (M X P S : Type) where
  row : Nat
  seen : Nat
  model : M
  scores : S
  bits : BitVec 32
  pending : Reading X
  saved : P

variable (p : Policy M X P S)

def issue (row seen : Nat) (m : M) (s : S) (bits : BitVec 32) (r : Reading X) :=
  State.mk row seen m s bits r (p.predict m r.features)

def step (st : State M X P S) (next : Reading X) :=
  match (resolve st.pending next).label with
  | none => issue p (st.row + 1) st.seen st.model st.scores st.bits next
  | some y =>
    let scores := if p.first ≤ st.row ∧ p.warm ≤ st.seen then
        p.record st.scores st.saved y else st.scores
    let model := p.train st.model st.pending.features y
    issue p (st.row + 1) (st.seen + 1) model scores (push st.bits y) next

-- The reference has no pending state. Predict from the previous model
-- for each training example. Only after constructing this full list do
-- we drop the unscored prefix and aggregate the remaining predictions.
def predictions (m : M) : List (X × Bool) → List (P × Bool)
  | [] => []
  | (x, y) :: rest => (p.predict m x, y) :: predictions (p.train m x y) rest

theorem issued_prediction (m : M) (xs : List (X × Bool)) (i : Nat) :
    (predictions p m xs)[i]? = xs[i]?.map fun e =>
      let prior := (xs.take i).foldl (fun model a => p.train model a.1 a.2) m
      (p.predict prior e.1, e.2) := by
  induction xs generalizing m i with
  | nil => simp [predictions]
  | cons e xs ih =>
    cases i <;> simp [predictions, ih]

theorem scored_answers (m : M) (xs : List (X × Bool)) (k : Nat) :
    let scored := (predictions p m xs).drop k
    scored.map Prod.snd = (xs.map Prod.snd).drop k ∧ scored.length = xs.length - k := by
  have labels : (predictions p m xs).map Prod.snd = xs.map Prod.snd := by
    induction xs generalizing m with
    | nil => rfl
    | cons e xs ih => simp [predictions, ih]
  have size := congrArg List.length labels
  simp only [List.length_map] at size
  simp [List.map_drop, labels, size]

def unscored (row seen : Nat) (es : List (X × Status)) :=
  max (p.warm - seen) (examples (es.take (p.first - row))).length

def reference (row seen : Nat) (m : M) (s : S) (bits : BitVec 32)
    (first : Reading X) (rows : List (Reading X)) :=
  let es := events first rows
  let xs := examples es
  let scored := (predictions p m xs).drop (unscored p row seen es)
  issue p (row + rows.length) (seen + xs.length)
    (xs.foldl (fun model e => p.train model e.1 e.2) m)
    (scored.foldl (fun totals e => p.record totals e.1 e.2) s)
    ((xs.map Prod.snd).foldl push bits) (rows.getLastD first)

private theorem omit_cons (row seen : Nat) (x : X) (status : Status)
    (es : List (X × Status)) :
    unscored p row seen ((x, status) :: es) =
      if status.label.isSome then
        if p.first ≤ row ∧ p.warm ≤ seen then 0 else unscored p (row+1) (seen+1) es + 1
      else unscored p (row+1) seen es := by
  unfold unscored
  by_cases early : row < p.first
  · rw [show p.first - row = p.first - (row+1) + 1 by omega, List.take_succ_cons]
    cases h : status.label <;> simp [examples, h, Nat.not_le.mpr early] <;> omega
  · rw [show p.first - row = 0 by omega, show p.first - (row+1) = 0 by omega]
    simp [examples, Nat.le_of_not_lt early]
    split <;> omega

-- When an issue is eligible, both clocks stay ready for the rest of
-- the stream, however many intervening questions get skipped.
private theorem omit_ready (row seen : Nat) (es : List (X × Status))
    (ready : p.first ≤ row ∧ p.warm ≤ seen) : unscored p (row+1) (seen+1) es = 0 := by
  simp [unscored, show p.first - (row+1) = 0 by omega, show p.warm - (seen+1) = 0 by omega,
    examples]

theorem pending_replay (row seen : Nat) (m : M) (s : S) (bits : BitVec 32)
    (first : Reading X) (rows : List (Reading X)) :
    rows.foldl (step p) (issue p row seen m s bits first) =
      reference p row seen m s bits first rows := by
  induction rows generalizing row seen m s bits first with
  | nil => simp [reference, events, examples, predictions]
  | cons next rest ih =>
    have pairs : events first (next :: rest) =
        (first.features, resolve first next) :: events next rest := rfl
    have inc (a b : Nat) : a + 1 + b = a + (b + 1) := by omega
    rw [List.foldl_cons]
    cases h : (resolve first next).label with
    | none =>
      have skip : step p (issue p row seen m s bits first) next =
          issue p (row+1) seen m s bits next := by simp [step, issue, h]
      rw [skip, ih]
      simp [reference, pairs, omit_cons, examples, h, List.getLast?_cons, inc]
    | some y =>
      have learn : step p (issue p row seen m s bits first) next =
          issue p (row+1) (seen+1) (p.train m first.features y)
            (if p.first ≤ row ∧ p.warm ≤ seen then p.record s (p.predict m first.features) y
             else s) (push bits y) next := by simp [step, issue, h]; rfl
      rw [learn, ih]
      by_cases ready : p.first ≤ row ∧ p.warm ≤ seen
      · simp [reference, pairs, omit_cons, examples, h, ready, omit_ready p row seen _ ready,
          predictions, List.getLast?_cons, inc]
      · simp [reference, pairs, omit_cons, examples, h, ready, predictions, List.getLast?_cons, inc]

-- Unlike an uninterrupted replay, the host restoring the question might
-- compute a slightly different sigmoid. Even for an arbitrary saved value,
-- only this first resolution can score it. All later predictions are local.
theorem restored_question (st : State M X P S) (next : Reading X) (rest : List (Reading X)) :
    (next :: rest).foldl (step p) st =
      match (resolve st.pending next).label with
      | none => reference p (st.row+1) st.seen st.model st.scores st.bits next rest
      | some y =>
        reference p (st.row+1) (st.seen+1) (p.train st.model st.pending.features y)
          (if p.first ≤ st.row ∧ p.warm ≤ st.seen then p.record st.scores st.saved y
           else st.scores) (push st.bits y) next rest := by
  cases h : (resolve st.pending next).label <;> simp [step, h, pending_replay]

-- Split after any nonempty prefix, including just the first reading.
-- The first pair spanning the checkpoint is still in the reference,
-- and the last row supplies the one outstanding forecast.
theorem pending_restart {Bytes : Type} (save : State M X P S → Bytes)
    (load : Bytes → State M X P S) (lossless : ∀ st, load (save st) = st)
    (m : M) (s : S) (first : Reading X) (rows : List (Reading X)) (k : Nat) :
    let init := issue p 1 0 m s 0#32 first
    (rows.drop k).foldl (step p) (load (save ((rows.take k).foldl (step p) init))) =
      reference p 1 0 m s 0#32 first rows := by
  intro init
  rw [Streaming.forecast_restart _ _ _ _ _ _ lossless]
  exact pending_replay p _ _ _ _ _ _ _

end Pending
