import ClassRuns
import TargetFolds

namespace TargetStream

open ClassRuns Sampling

-- Each call returns a bounded index and the next generator state. A
-- generator can take several raw words to answer one such request.
abbrev Source (S : Type) := (i : Nat) → S → Fin (i+1) × S

variable {S : Type} (next : Source S)

def bounds : Nat → List Nat
  | 0 | 1 => []
  | i+2 => (i+1) :: bounds (i+1)

theorem bound_count (m : Nat) : (bounds m).length = m-1 := by
  cases m with
  | zero => rfl
  | succ m =>
    cases m with
    | zero => rfl
    | succ i => rw [bounds, List.length_cons, bound_count]; omega

def advance (s : S) (requests : List Nat) :=
  requests.foldl (fun state i => (next i state).2) s

-- Store returns by the upper bound that requested them. No entry at
-- zero is read by the descending swap loop.
def draws : Nat → S → Draw × S
  | 0, s | 1, s => (fun i => ⟨i, by omega⟩, s)
  | i+2, s =>
    let pair := next (i+1) s
    let rest := draws (i+1) pair.2
    (fun j => if h : i+1 = j then h ▸ pair.1 else rest.1 j, rest.2)

theorem draw_state (m : Nat) (s : S) : (draws next m s).2 = advance next s (bounds m) := by
  cases m with
  | zero => rfl
  | succ m =>
    cases m with
    | zero => rfl
    | succ i =>
      rw [draws, bounds]
      exact draw_state (i+1) (next (i+1) s).2

theorem draw_slot (m i : Nat) (s : S) (pos : 0 < i) (inside : i < m) :
    (draws next m s).1 i =
      (next i (advance next s ((bounds m).take (m-1-i)))).1 := by
  match m with
  | 0 | 1 => omega
  | j+2 =>
    by_cases last : j+1 = i
    · subst i
      simp [draws, advance]
    · have index : j+2-1-i = (j+1-1-i)+1 := by omega
      rw [draws, bounds, index, List.take_succ_cons]
      simp only [last, ↓reduceDIte]
      exact draw_slot (j+1) i (next (j+1) s).2 pos (by omega)

-- The production loop draws and swaps immediately. The previous
-- permutation proofs use a function of the upper bound instead.
def swapLoop : (m : Nat) → (xs : Array Nat) → m ≤ xs.size → S → Array Nat × S
  | 0, xs, _, s | 1, xs, _, s => (xs, s)
  | i+2, xs, h, s =>
    let d := next (i+1) s
    swapLoop (i+1) (xs.swap (i+1) d.1.val (by omega) (by omega)) (by simp; omega) d.2

theorem swap_trace (m : Nat) (xs : Array Nat) (h : m ≤ xs.size) (s : S) (trace : Draw)
    (agree : ∀ i, 0 < i → i < m → trace i = (draws next m s).1 i) :
    swapLoop next m xs h s =
      (Stratified.shufflePrefix trace m xs h, (draws next m s).2) := by
  induction m generalizing xs s with
  | zero => rfl
  | succ m ih =>
    cases m with
    | zero => rfl
    | succ i =>
      have top := agree (i+1) (by omega) (by omega)
      simp only [draws, ↓reduceDIte] at top
      rw [swapLoop, Stratified.shufflePrefix, draws]
      simp only [top]
      apply ih
      intro j pos inside
      have ne : i+1 ≠ j := by omega
      simpa only [draws, ne, ↓reduceDIte] using agree j pos (by omega)

def requests (gs : List (List Nat)) := gs.flatMap fun g => bounds g.length

theorem class_count (n : Nat) (label : Nat → Nat) :
    let gs := visit n label
    (requests gs).length + gs.length = n := by
  have sizes (xs : List (List Nat)) (live : ∀ g ∈ xs, g ≠ []) :
      (requests xs).length + xs.length = xs.flatten.length := by
    induction xs with
    | nil => rfl
    | cons g gs ih =>
      obtain ⟨head, tail⟩ := List.forall_mem_cons.mp live
      specialize ih tail
      have := List.length_pos_iff.mpr head
      rw [requests, List.flatMap_cons, List.length_append, bound_count,
        List.length_cons, List.flatten_cons, List.length_append]
      unfold requests at ih
      omega
  obtain ⟨_, live, perm⟩ := visit_shape n label
  exact (sizes _ live).trans (perm.length_eq.trans List.length_range)

-- Process the class runs sequentially, passing the state left by
-- each shuffle to the next one, including across singleton classes.
def walk (k offset : Nat) : List (List Nat) → S → List (Nat × Nat) × S
  | [], s => ([], s)
  | g :: gs, s =>
    let values := (Stratified.deal k offset g.length).mergeSort fun a b => decide (a ≤ b)
    let d := draws next values.length s
    let rest := walk k (offset + g.length) gs d.2
    (g.zip (reshuffle d.1 values) ++ rest.1, rest.2)

theorem walk_state (k offset : Nat) (gs : List (List Nat)) (s : S) :
    (walk next k offset gs s).2 = advance next s (requests gs) := by
  induction gs generalizing offset s with
  | nil => rfl
  | cons g gs ih =>
    simp only [walk, ih, draw_state, List.length_mergeSort, Stratified.deal,
      List.length_map, List.length_range', requests, List.flatMap_cons, advance, List.foldl_append]

private theorem deals_congr {a b : List Nat → Draw} (k offset : Nat) (gs : List (List Nat))
    (agree : ∀ g ∈ gs, a g = b g) :
    deals (Stratified.shuffled a) k offset gs = deals (Stratified.shuffled b) k offset gs := by
  induction gs generalizing offset with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp agree
    rw [deals, deals, ih _ tail]
    simp only [Stratified.shuffled, head]

-- Connecting to the stateless per-class shuffle proof requires distinct
-- row lists: the same list cannot stand for two different draw segments.
theorem walk_trace (k offset : Nat) (gs : List (List Nat)) (unique : gs.Nodup) (s : S) :
    ∃ trace, (walk next k offset gs s).1 = deals (Stratified.shuffled trace) k offset gs := by
  induction gs generalizing offset s with
  | nil => exact ⟨fun _ i => ⟨i, by omega⟩, rfl⟩
  | cons g gs ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp unique
    let values := (Stratified.deal k offset g.length).mergeSort fun a b => decide (a ≤ b)
    let d := draws next values.length s
    obtain ⟨t, rest⟩ := ih (offset + g.length) tail d.2
    let trace := fun r => if r = g then d.1 else t r
    have after : ∀ r ∈ gs, t r = trace r := by
      intro r hr
      have ne : r ≠ g := fun eq => fresh (eq ▸ hr)
      simp [trace, ne]
    refine ⟨trace, ?_⟩
    rw [deals, ← deals_congr _ _ _ after]
    change g.zip (reshuffle d.1 values) ++ (walk next k (offset + g.length) gs d.2).1 = _
    rw [rest]
    simp only [trace, Stratified.shuffled, ↓reduceIte, reshuffle, values]

-- The routing bit comes from the raw response. The argument label
-- can subsequently be replaced by compact, equality-preserving codes.
def ready (k : Nat) (gs : List (List Nat)) := gs.any fun g => decide (k ≤ g.length)

def plan (byClass : Bool) (n k : Nat) (label : Nat → Nat) (s : S) : Option (List Nat) × S :=
  if byClass then
    let gs := visit n label
    if ready k gs then
      let w := walk next k 0 gs s
      (some ((List.range n).map (Stratified.scatter w.1)), w.2)
    else (none, s)
  else
    let d := draws next n s
    (some ((List.range n).map (TargetFolds.labels n k (permuted n d.1))), d.2)

def schedule (byClass : Bool) (n k : Nat) (label : Nat → Nat) :=
  let gs := visit n label
  if byClass then if ready k gs then requests gs else [] else bounds n

theorem plan_state (byClass : Bool) (n k : Nat) (label : Nat → Nat) (s : S) :
    (plan next byClass n k label s).2 = advance next s (schedule byClass n k label) := by
  simp only [plan, schedule]
  split
  · split
    · exact walk_state ..
    · rfl
  · exact draw_state ..

theorem successive (a b : Bool) (n k m l : Nat) (x y : Nat → Nat) (s : S) :
    (plan next b m l y (plan next a n k x s).2).2 =
      advance next s (schedule a n k x ++ schedule b m l y) := by
  rw [plan_state, plan_state]
  exact (List.foldl_append ..).symm

theorem rejected (n k : Nat) (label : Nat → Nat) (s : S) :
    plan next true n k label s = (none, s) ↔
      ∀ i < n, (Selection.groupRows n label (label i)).length < k := by
  simp only [plan, ↓reduceIte, ready, feasible]
  split <;> simp_all

-- For at least two observed classes the route is observable even
-- without the returned IDs: n-1 bounded requests versus n-C or zero.
-- This is not a statement about the number of raw generator words.
theorem route_iff {n : Nat} {x y : Nat → Nat} (same : SameClasses n x y)
    (many : 2 ≤ (visit n x).length) (a b : Bool) (k : Nat) :
    schedule a n k x = schedule b n k y ↔ a = b := by
  have count := class_count n x
  have shorter : (schedule true n k x).length < (bounds n).length := by
    simp only [schedule, ↓reduceIte, bound_count]
    split
    · omega
    · rw [List.length_nil]; omega
  have different : schedule true n k x ≠ bounds n :=
    fun eq => Nat.ne_of_lt shorter (congrArg List.length eq)
  have replace : schedule b n k y = schedule b n k x := by
    rw [schedule, schedule, (visit_iff ..).mpr same]
  rw [replace]
  cases a <;> cases b <;> simp only [Bool.false_eq_true, Bool.true_eq_false, iff_false, iff_self]
  · exact Ne.symm different
  · exact different

theorem coded_plan {n : Nat} {label : Nat → Nat} {keys : List Nat}
    (sorted : keys.Pairwise (· < ·)) (known : ∀ i < n, label i ∈ keys)
    (byClass : Bool) (k : Nat) (s : S) :
    plan next byClass n k (ClassColumns.slot keys ∘ label) s =
      plan next byClass n k label s := by
  rw [plan, plan, compact_visit sorted known]

theorem accepted {n k : Nat} (hk : 2 ≤ k) (fits : k ≤ n) (byClass : Bool)
    (label : Nat → Nat) (s : S) (out : List Nat)
    (hit : (plan next byClass n k label s).1 = some out) :
    ∃ p d, TargetSplits.assign n p k = some d ∧ (List.range n).map d = out := by
  cases byClass with
  | false =>
    exact ⟨_, _, TargetFolds.shuffled n k (draws next n s).1 hk fits, Option.some.inj hit⟩
  | true =>
    simp only [plan, ↓reduceIte] at hit
    split at hit
    · obtain ⟨trace, eq⟩ := walk_trace next k 0 _ (visit_shape n label).1 s
      simp only [eq, Option.some.injEq] at hit
      refine ⟨_, _, run_partition (Stratified.shuffled trace) hk fits label, ?_⟩
      rw [← hit]
      exact List.map_congr_left fun i hi => ite_eq_left (List.mem_range.mp hi)
    · contradiction

end TargetStream
