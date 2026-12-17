import FoldBuffers

namespace SplitSnapshots

open CrossFit FoldBuffers

-- Model one-dimensional integer arrays and boolean masks in logical
-- iteration order. A negative stride need not reverse a mask's row IDs.
inductive Side where
  | ids (indices : List Int)
  | mask (bits : List Bool)
  deriving DecidableEq

def positions (bits : List Bool) :=
  (List.range bits.length).filter fun i => bits[i]? == some true

theorem mask_positions (bits : List Bool) :
    (positions bits).Pairwise (· < ·) ∧
      ∀ i, i ∈ positions bits ↔ bits[i]? = some true := by
  refine ⟨List.pairwise_lt_range.filter _, ?_⟩
  intro i
  simp only [positions, List.mem_filter, List.mem_range, beq_iff_eq]
  exact ⟨And.right, fun h => ⟨(List.getElem?_eq_some_iff.mp h).choose, h⟩⟩

variable {X Y : Type}

-- Indexing a Python column with the mask skips elements in a single
-- scan. The Rust plan instead gathers the indices returned by flatnonzero.
def masked (x : Nat → X) : List Bool → List X
  | [] => []
  | b :: bs =>
    let tail := masked (x ∘ Nat.succ) bs
    if b then x 0 :: tail else tail

theorem mask_gather (x : Nat → X) (bits : List Bool) :
    masked x bits = (positions bits).map x := by
  induction bits generalizing x with
  | nil => simp [masked, positions]
  | cons b bs ih =>
    rw [masked, ih]
    cases b <;>
      simp [positions, List.range_succ_eq_map, List.filter_map, Function.comp_def]

def Side.rows : Side → List Nat
  | .ids xs => xs.map Int.toNat
  | .mask bs => positions bs

def Side.Valid (n : Nat) : Side → Prop
  | .ids xs => xs ≠ [] ∧ ∀ i ∈ xs, 0 ≤ i ∧ i < n
  | .mask bs => bs.length = n ∧ positions bs ≠ []

instance (n : Nat) (r : Side) : Decidable (r.Valid n) := by
  cases r <;> unfold Side.Valid <;> infer_instance

def checked (n : Nat) (r : Side) :=
  if r.Valid n then some r.rows else none

theorem checked_rows (n : Nat) (r : Side) (ids : List Nat) :
    checked n r = some ids ↔ r.Valid n ∧ ids = r.rows ∧
      ids ≠ [] ∧ ∀ i ∈ ids, i < n := by
  unfold checked
  split
  · rename_i ok
    refine ⟨fun h => ?_, fun h => by rw [h.2.1]⟩
    cases h
    refine ⟨ok, rfl, ?_⟩
    cases r with
    | ids xs =>
      obtain ⟨ne, inside⟩ := ok
      simp only [Side.rows, ne_eq, List.map_eq_nil_iff, List.mem_map]
      refine ⟨ne, ?_⟩
      rintro i ⟨a, ha, rfl⟩
      have := inside a ha
      omega
    | mask bs =>
      obtain ⟨size, ne⟩ := ok
      refine ⟨ne, ?_⟩
      intro i hit
      rw [← size]
      exact List.mem_range.mp (List.mem_filter.mp hit).1
  · simp_all

-- m is half the unsigned word modulus. Narrow signed values are sign
-- extended before conversion. Wider source dtypes require a prior bounds
-- check in Python. Rows in a NumPy axis fit the positive signed range.
def word (m : Nat) (i : Int) := (i % (2 * (m : Int))).toNat

theorem word_index (m n : Nat) (i : Int) (axis : n ≤ m)
    (fits : -(m : Int) ≤ i ∧ i < 2 * (m : Int)) :
    (word m i < n ↔ 0 ≤ i ∧ i < n) ∧ (0 ≤ i → word m i = i.toNat) := by
  unfold word
  by_cases h : 0 ≤ i
  · rw [Int.emod_eq_of_lt h fits.2]
    omega
  · rw [← Int.add_emod_right, Int.emod_eq_of_lt (by omega) (by omega)]
    omega

def Side.Fits (m : Nat) : Side → Prop
  | .ids xs => ∀ i ∈ xs, -(m : Int) ≤ i ∧ i < 2 * (m : Int)
  | .mask _ => True

-- This models the bounds and nonempty checks, not the additional
-- per-estimator requirements on overlap, repetition or class support.
def native (m n : Nat) : Side → Option (List Nat)
  | .mask bs => checked n (.mask bs)
  | .ids xs =>
    let ids := xs.map (word m)
    if ids ≠ [] ∧ ∀ i ∈ ids, i < n then some ids else none

theorem native_rows (m n : Nat) (r : Side) (axis : n ≤ m) (fits : r.Fits m) :
    native m n r = checked n r := by
  cases r with
  | mask => rfl
  | ids xs =>
    have test : (∀ j ∈ xs.map (word m), j < n) ↔ ∀ i ∈ xs, 0 ≤ i ∧ i < n := by
      constructor
      · intro h i hi
        exact (word_index m n i axis (fits i hi)).1.mp (h _ (List.mem_map_of_mem hi))
      · intro h j hj
        obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hj
        exact (word_index m n i axis (fits i hi)).1.mpr (h _ hi)
    simp only [native, test, checked, Side.Valid, Side.rows, ne_eq, List.map_eq_nil_iff]
    split
    · rename_i ok
      exact congrArg some (List.map_congr_left fun i hi =>
        (word_index m n i axis (fits i hi)).2 (ok.2 i hi).1)
    · rfl

-- Each element of a finite trace represents one pair with exactly two
-- yields. A resume may rewrite ANY backing storage, including storage
-- shared by both views. Asking for the absent third item runs `close`.
-- Advancing the outer iterator is part of the next pair's `first`, or
-- the terminal `finish` if there are no more pairs.
structure Pair (S : Type) where
  first : S → S
  train : S → Side
  second : S → S
  test : S → Side
  close : S → S

variable {S : Type}

abbrev Raw := Side × Side

def after (s : S) (p : Pair S) := p.close (p.second (p.first s))

def yielded (s : S) (p : Pair S) : Raw :=
  (p.train (p.first s), p.test (p.second (p.first s)))

-- In the native fast path the two views of an ordinary tuple, list or
-- array are read together after unpacking. Their values must still agree
-- with the individual yields; they need not survive the next outer call.
def delayed (s : S) (p : Pair S) : Raw :=
  (p.train (after s p), p.test (after s p))

def snapshot (borrow : Pair S → Bool) (finish : S → S) :
    List (Pair S) → S → List Raw × S
  | [], s => ([], finish s)
  | p :: ps, s =>
    let a := p.first s
    let b := p.second a
    let c := p.close b
    let saved := if borrow p then (p.train c, p.test c) else (p.train a, p.test b)
    let rest := snapshot borrow finish ps c
    (saved :: rest.1, rest.2)

def Stable (borrow : Pair S → Bool) (ps : List (Pair S)) :=
  ∀ p ∈ ps, borrow p = true → ∀ s, delayed s p = yielded s p

theorem safe_borrow (borrow : Pair S → Bool) (finish : S → S) (ps : List (Pair S))
    (s : S) (stable : Stable borrow ps) :
    snapshot borrow finish ps s = snapshot (fun _ => false) finish ps s := by
  induction ps generalizing s with
  | nil => rfl
  | cons p ps ih =>
    have tail : Stable borrow ps :=
      fun r hr => stable r (List.mem_cons_of_mem _ hr)
    rw [snapshot, snapshot, ih _ tail]
    cases use : borrow p with
    | false => rfl
    | true =>
      have eq := stable p List.mem_cons_self use s
      simp only [delayed, after, yielded] at eq
      simp only [↓reduceIte, Bool.false_eq_true, eq]

-- An actual counterexample to borrowing a lazy pair. The same cell is
-- reused for both sides and cleared on exhaustion.
theorem lazy_overwrite (a b cleared : Side) (different : a ≠ b) :
    let p : Pair Side := ⟨fun _ => a, id, fun _ => b, id, fun _ => cleared⟩
    delayed cleared p ≠ yielded cleared p := by
  simp [delayed, yielded, after]
  grind

-- Each saved pair can be reconstructed just from its own yields and
-- the state reached by replaying the preceding prefix. In particular,
-- `finish` can destroy every remaining buffer.
theorem snapshot_at (borrow : Pair S → Bool) (finish : S → S) (ps : List (Pair S))
    (s : S) (stable : Stable borrow ps) (i : Nat) (p : Pair S) (hit : ps[i]? = some p) :
    (snapshot borrow finish ps s).1[i]? =
      some (yielded ((ps.take i).foldl after s) p) := by
  rw [safe_borrow borrow finish ps s stable]
  clear stable
  induction ps generalizing i s with
  | nil => simp at hit
  | cons q qs ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hit
      subst q
      rfl
    | succ i =>
      exact ih (after s q) i hit

theorem snapshot_size (borrow : Pair S → Bool) (finish : S → S) (ps : List (Pair S)) (s : S) :
    (snapshot borrow finish ps s).1.length = ps.length ∧
      (snapshot borrow finish ps s).2 = finish (ps.foldl after s) := by
  induction ps generalizing s with
  | nil => simp [snapshot]
  | cons p ps ih =>
    obtain ⟨len, last⟩ := ih (after s p)
    simp only [after] at len last
    simp only [snapshot, List.length_cons, List.foldl_cons, after, len, last, and_self]

theorem snapshot_prefix (borrow : Pair S → Bool) (finish other : S → S)
    (ps rest : List (Pair S)) (s : S) :
    (snapshot borrow finish (ps ++ rest) s).1.take ps.length =
      (snapshot borrow other ps s).1 := by
  induction ps generalizing s with
  | nil => simp [snapshot]
  | cons p ps ih =>
    simp only [List.cons_append, snapshot, List.length_cons, List.take_succ_cons, ih]

def readPair (read : Side → Option (List Nat)) (r : Raw) : Option Fold := do
  return ⟨← read r.1, ← read r.2⟩

def prepare (read : Side → Option (List Nat)) (log : List Raw) :=
  if log.isEmpty then none else log.mapM (readPair read)

def decode (r : Raw) : Fold := ⟨r.1.rows, r.2.rows⟩

theorem accepted_plan (n : Nat) (log : List Raw) (plan : List Fold) :
    prepare (checked n) log = some plan ↔
      log ≠ [] ∧ (∀ r ∈ log, r.1.Valid n ∧ r.2.Valid n) ∧ plan = log.map decode := by
  have check (xs : List Raw) (fs : List Fold) :
      xs.mapM (readPair (checked n)) = some fs ↔
        (∀ r ∈ xs, r.1.Valid n ∧ r.2.Valid n) ∧ fs = xs.map decode := by
    induction xs generalizing fs with
    | nil => simp [eq_comm]
    | cons r rs ih =>
      rw [List.mapM_cons, List.forall_mem_cons]
      by_cases a : r.1.Valid n
      case neg => simp [readPair, checked, a]
      by_cases b : r.2.Valid n
      case neg => simp [readPair, checked, a, b]
      have ready : readPair (checked n) r = some (decode r) := by
        simp [readPair, checked, a, b, decode]
      rw [ready]
      cases tail : rs.mapM (readPair (checked n)) with
      | none =>
        have bad : ¬∀ r ∈ rs, r.1.Valid n ∧ r.2.Valid n := by
          intro ok
          have eq := (ih _).mpr ⟨ok, rfl⟩
          rw [tail] at eq
          contradiction
        simp only [bad, and_false, false_and]
        simp
      | some rest =>
        obtain ⟨valid, rfl⟩ := (ih rest).mp tail
        simp [a, b, eq_comm]
        exact fun _ u v => valid (u, v)
  cases log <;> simp only [prepare, List.isEmpty, Bool.false_eq_true, ↓reduceIte, check] <;> simp

theorem native_plan (m n : Nat) (log : List Raw) (axis : n ≤ m)
    (fits : ∀ r ∈ log, r.1.Fits m ∧ r.2.Fits m) :
    prepare (native m n) log = prepare (checked n) log := by
  have same : log.mapM (readPair (native m n)) = log.mapM (readPair (checked n)) := by
    induction log with
    | nil => rfl
    | cons r rs ih =>
      obtain ⟨⟨a, b⟩, tail⟩ := List.forall_mem_cons.mp fits
      have eq : readPair (native m n) r = readPair (checked n) r := by
        rw [readPair, native_rows m n _ axis a, native_rows m n _ axis b]
        rfl
      rw [List.mapM_cons, List.mapM_cons, eq, ih tail]
  simp only [prepare, same]

-- The split at index i has exactly the source's training and test rows.
-- No complement, sorting, uniqueness or coverage assumptions are needed.
theorem owned_fold {n i : Nat} {ps : List (Pair S)} {s : S} {p : Pair S}
    {borrow : Pair S → Bool} {finish : S → S} {plan : List Fold}
    (stable : Stable borrow ps) (hit : ps[i]? = some p)
    (ok : prepare (checked n) (snapshot borrow finish ps s).1 = some plan) :
    plan.length = ps.length ∧
      plan[i]? = some (decode (yielded ((ps.take i).foldl after s) p)) := by
  obtain ⟨_, _, rfl⟩ := (accepted_plan _ _ _).mp ok
  rw [List.length_map, (snapshot_size borrow finish ps s).1, List.getElem?_map,
    snapshot_at borrow finish ps s stable i p hit]
  exact ⟨rfl, rfl⟩

-- Compose the borrowed-view rule and word conversion with the actual
-- plan lookup. Joint uniqueness is a further check on these saved rows.
theorem native_fold {m n i : Nat} {ps : List (Pair S)} {s : S} {p : Pair S}
    {borrow : Pair S → Bool} {finish : S → S} {plan : List Fold}
    (axis : n ≤ m) (stable : Stable borrow ps) (hit : ps[i]? = some p)
    (fits : ∀ r ∈ (snapshot borrow finish ps s).1, r.1.Fits m ∧ r.2.Fits m)
    (ok : prepare (native m n) (snapshot borrow finish ps s).1 = some plan) :
    plan.length = ps.length ∧
      plan[i]? = some (decode (yielded ((ps.take i).foldl after s) p)) := by
  rw [native_plan m n _ axis fits] at ok
  exact owned_fold stable hit ok

variable {C A E : Type}

-- Candidates are positions or estimator configurations, possibly repeated.
-- The trace lists evaluation requests, not the order workers finish them.
def requests (cs : List C) (plan : List Fold) :=
  cs.flatMap fun c => plan.map (Prod.mk c)

private theorem request_count (cs : List C) (plan : List Fold) :
    (requests cs plan).length = cs.length * plan.length := by
  induction cs with
  | nil => simp [requests]
  | cons c cs ih =>
    unfold requests at *
    rw [List.flatMap_cons, List.length_append, ih, List.length_map, List.length_cons,
      Nat.succ_mul, Nat.add_comm]

-- Hit the same held-out split on every replay, even after all producer
-- buffers have been changed by the final next() call.
theorem candidate_replay {n i : Nat} {ps : List (Pair S)} {s : S} {p : Pair S}
    {borrow : Pair S → Bool} {finish : S → S} {plan : List Fold}
    (stable : Stable borrow ps) (hit : ps[i]? = some p)
    (ok : prepare (checked n) (snapshot borrow finish ps s).1 = some plan)
    (before : List C) (c : C) (rest : List C) :
    (requests (before ++ c :: rest) plan)[before.length * ps.length + i]? =
      some (c, decode (yielded ((ps.take i).foldl after s) p)) := by
  obtain ⟨size, row⟩ := owned_fold stable hit ok
  have valid := (List.getElem?_eq_some_iff.mp hit).choose
  have count := request_count before plan
  rw [size] at count
  rw [show requests (before ++ c :: rest) plan =
      requests before plan ++ (plan.map (Prod.mk c) ++ requests rest plan) by
        simp only [requests, List.flatMap_append, List.flatMap_cons]]
  rw [List.getElem?_append_right (by omega), count, Nat.add_sub_cancel_left,
    List.getElem?_append_left (by rw [List.length_map, size]; exact valid),
    List.getElem?_map, row]
  rfl

-- Keep the fold available to the callback: some candidates project
-- columns by its training rows. Except stops at the first error.
theorem ordered_requests (cs : List C) (plan : List Fold)
    (step : A → C → Fold → Except E A) (state : A) :
    cs.foldlM (fun a c => plan.foldlM (fun v f => step v c f) a) state =
    (requests cs plan).foldlM (fun a cf => step a cf.1 cf.2) state := by
  induction cs generalizing state with
  | nil => rfl
  | cons c cs ih =>
    rw [show requests (c :: cs) plan = plan.map (Prod.mk c) ++ requests cs plan from rfl]
    simp only [List.foldlM_cons, List.foldlM_append, List.foldlM_map]
    exact congrArg (fun k => Bind.bind _ k) (funext ih)

-- Compare nested evaluation with a flat, independent ordered gather.
-- Arbitrary state can record every call.
abbrev Data (X Y : Type) := List (X × Y) × List (X × Y)

def direct (x : Nat → X) (y : Nat → Y) (f : Fold) : Data X Y :=
  (f.train.map fun i => (x i, y i), f.test.map fun i => (x i, y i))

theorem ordered_evaluation (cs : List C) (plan : List Fold) (x : Nat → X) (y : Nat → Y)
    (call : A → C → Data X Y → Except E A) (state : A) :
    cs.foldlM (fun a c => plan.foldlM
      (fun v f => call v c (pairs (gather x y f) y)) a) state =
    (requests cs plan).foldlM (fun a cf => call a cf.1 (direct x y cf.2)) state := by
  simp only [paired_rows, direct]
  exact ordered_requests cs plan (fun a c f => call a c (direct x y f)) state

-- GraphicalLassoCV computes fixed statistics once per fold, then runs
-- a path on each cached pair every round. The next grid may depend on
-- all previous scores. Warm starts within a fold are part of `path`.
variable {Stats Scores : Type}

def refine (stats : List Stats) (path : A → Stats → Scores)
    (update : A → List Scores → Except E A) : Nat → A → Except E A
  | 0, a => .ok a
  | rounds+1, a => do
    let next ← update a (stats.map (path a))
    refine stats path update rounds next

theorem refinement_cache (plan : List Fold) (x : Nat → X) (y : Nat → Y)
    (summary : Data X Y → Stats) (path : A → Stats → Scores)
    (update : A → List Scores → Except E A) (rounds : Nat) (state : A) :
    refine (plan.map fun f => summary (pairs (gather x y f) y)) path update rounds state =
    (List.range rounds).foldlM
      (fun a _ => update a (plan.map fun f => path a (summary (direct x y f)))) state := by
  induction rounds generalizing state with
  | zero => rfl
  | succ rounds ih =>
    rw [refine, List.range_succ_eq_map, List.foldlM_cons]
    simp only [List.map_map, Function.comp_def, paired_rows, direct, List.foldlM_map]
    simp only [paired_rows, direct] at ih
    exact congrArg (fun k => Bind.bind _ k) (funext ih)

-- A precomputed kernel or distance matrix has *training* columns on
-- both sides, in the same order as the training responses.
def kernelBlock (kernel : Nat → Nat → X) (rows cols : List Nat) :=
  rows.map fun i => cols.map (kernel i)

theorem pairwise_cell (kernel : Nat → Nat → X) (y : Nat → Y) (fold : Fold)
    (rows : List Nat) (r c i j : Nat)
    (row : rows[r]? = some i) (col : fold.train[c]? = some j) :
    ((kernelBlock kernel rows fold.train)[r]?.bind fun v => v[c]?) = some (kernel i j) ∧
      (fold.train.map y)[c]? = some (y j) ∧ (rows.map y)[r]? = some (y i) := by
  simp only [kernelBlock, List.getElem?_map, row, col, Option.map_some,
    Option.bind_some, and_self]

end SplitSnapshots
