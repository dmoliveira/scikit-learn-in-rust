import Std

namespace RegressionCheckpoint

-- Encode finite nonnegative values in units of the least subnormal.
-- On successful merges zero is an identity and two positive arguments
-- give at least two units. Do not assume exact addition or associativity.
structure Additions where
  add : Nat → Nat → Nat
  left (n : Nat) : add 0 n = n
  right (n : Nat) : add n 0 = n
  both (x y : Nat) : 0 < x → 0 < y → 1 < add x y

theorem zero_sum (f : Additions) (x y : Nat) :
    f.add x y = 0 ↔ x = 0 ∧ y = 0 := by
  by_cases l : x = 0
  · simp [l, f.left]
  by_cases r : y = 0
  · simp [r, f.right]
  have := f.both x y (by omega) (by omega)
  omega

-- The leaf data for one output are the two stored bases: the target
-- and the already rounded residual. A zero-weight row is still counted.
inductive History (A : Type) where
  | empty
  | row (weight : Nat) (bases : A)
  | merge (left right : History A)

variable {A B : Type}

def rows : History A → Nat
  | .empty => 0
  | .row _ _ => 1
  | .merge l r => rows l + rows r

def active : History A → Nat
  | .empty => 0
  | .row w _ => if w = 0 then 0 else 1
  | .merge l r => active l + active r

def mass (f : Additions) : History A → Nat
  | .empty => 0
  | .row w _ => w
  | .merge l r => f.add (mass f l) (mass f r)

theorem contributor_count (f : Additions) (t : History A) :
    active t ≤ rows t ∧ (mass f t = 0 ↔ active t = 0) ∧
    (mass f t = 1 → active t = 1) := by
  induction t with
  | empty => simp [active, rows, mass]
  | row w _ => simp [active, rows, mass]; split <;> omega
  | merge l r il ir =>
    simp only [active, rows, mass]
    by_cases a : mass f l = 0
    · rw [a, f.left]; omega
    by_cases b : mass f r = 0
    · rw [b, f.right]; omega
    have := f.both (mass f l) (mass f r) (by omega) (by omega)
    omega

theorem sole_contributor (f : Additions) (t : History A) (pos : 0 < mass f t)
    (single : rows t = 1 ∨ mass f t = 1) : active t = 1 := by
  have := contributor_count f t
  omega

structure Storage (A B : Type) where
  zero : B
  observe : Nat → A → B
  combine : Nat → Nat → B → B → B

def run (f : Additions) (s : Storage A B) : History A → B
  | .empty => s.zero
  | .row w x => if w = 0 then s.zero else s.observe w x
  | .merge l r =>
      if mass f l = 0 then run f s r
      else if mass f r = 0 then run f s l
      else s.combine (mass f l) (mass f r) (run f s l) (run f s r)

theorem empty_summary (f : Additions) (s : Storage A B) (t : History A)
    (none : mass f t = 0) : run f s t = s.zero := by
  induction t with
  | empty => rfl
  | row w x => simp [run, show w = 0 from none]
  | merge l r _ ir =>
    obtain ⟨a, b⟩ := (zero_sum f (mass f l) (mass f r)).mp none
    simp [run, a, ir b]

theorem replay (f : Additions) (s : Storage A B) (t : History A) (one : active t = 1) :
    ∃ x, run f s t = s.observe (mass f t) x := by
  induction t with
  | empty => contradiction
  | row w x =>
    have nz : w ≠ 0 := by intro h; simp [active, h] at one
    exact ⟨x, by simp [run, mass, nz]⟩
  | merge l r il ir =>
    have a := (contributor_count f l).2.1
    have b := (contributor_count f r).2.1
    rw [active] at one
    by_cases zero : mass f l = 0
    · simpa [run, mass, zero, f.left] using ir (by omega)
    have right : mass f r = 0 := by omega
    simpa [run, mass, zero, right, f.right] using il (by omega)

def pad (x : A) (t : History A) : Nat → History A
  | 0 => t
  | n+1 => .merge (.row 0 x) (pad x t n)

theorem padding (f : Additions) (s : Storage A B) (t : History A) (x : A) (n : Nat) :
    rows (pad x t n) = rows t + n ∧ mass f (pad x t n) = mass f t ∧
    run f s (pad x t n) = run f s t := by
  induction n with
  | zero => exact ⟨rfl, rfl, rfl⟩
  | succ n ih =>
    simp [pad, rows, run, mass, f.left, ih.1, ih.2.1, ih.2.2]
    omega

-- Sufficiency here is for histories of stored base pairs. It does not
-- reconstruct a prediction from a rounded residual or invert subtraction.
theorem replay_iff (f : Additions) (s : Storage A B) (bases : B → A)
    (kept : ∀ w x, 0 < w → bases (s.observe w x) = x)
    (n w : Nat) (saved : B) (size : 0 < n) (pos : 0 < w) (single : n = 1 ∨ w = 1) :
    saved = s.observe w (bases saved) ↔
      ∃ t, rows t = n ∧ mass f t = w ∧ run f s t = saved := by
  constructor
  · intro eq
    let t := History.row w (bases saved)
    obtain ⟨count, weight, state⟩ := padding f s t (bases saved) (n-1)
    refine ⟨_, count.trans ?_, weight, state.trans ?_⟩
    · change 1 + (n-1) = n
      omega
    · simpa [t, run, Nat.ne_of_gt pos] using eq.symm
  · rintro ⟨t, rfl, rfl, rfl⟩
    obtain ⟨x, eq⟩ := replay f s t (sole_contributor f t pos single)
    rw [eq, kept _ _ pos]

-- Nonnegative stored totals. Neither target nor residual scatter belongs
-- here: a between-shard correction is not a sum of per-row losses.
structure Losses where
  under : Nat
  over : Nat
  squared : Nat
  relative : Nat

def Consistent (s : Losses) :=
  s.under = 0 → s.over = 0 → s.squared = 0 ∧ s.relative = 0

theorem row_losses (under : Bool) (magnitude : Nat) (square relative : Nat → Nat)
    (sq : square 0 = 0) (rel : relative 0 = 0) :
    Consistent ⟨if under then magnitude else 0, if under then 0 else magnitude,
      square magnitude, relative magnitude⟩ := by
  cases under <;> simp [Consistent] <;> intro h <;> simp [h, sq, rel]

def join (f : Additions) (x y : Losses) : Losses :=
  ⟨f.add x.under y.under, f.add x.over y.over,
   f.add x.squared y.squared, f.add x.relative y.relative⟩

theorem merged_losses (f : Additions) {x y : Losses} (a : Consistent x) (b : Consistent y) :
    Consistent (join f x y) := by
  simp only [Consistent, join, zero_sum] at *
  grind

theorem loss_guard (f : Additions) (s : Storage A Losses)
    (empty : Consistent s.zero) (row : ∀ w x, 0 < w → Consistent (s.observe w x))
    (combine : ∀ a b, s.combine a b = join f) (t : History A) :
    Consistent (run f s t) := by
  induction t with
  | empty => exact empty
  | row w x => rw [run]; split; exact empty; exact row _ _ (by omega)
  | merge l r il ir =>
    rw [run]
    split
    · exact ir
    split
    · exact il
    rw [combine]
    exact merged_losses f il ir

-- For equal widths, the Rust multi-output pass checks copies, then
-- recomputes the same pure update on each pair. Compare to allocating
-- a checked replacement vector once. Counters advance only on success.
def stage (pairs : List (A × A)) (update : A × A → A) (ok : A → Bool) :=
  if pairs.all (fun p => ok (update p)) then some (pairs.map update) else none

theorem preflight (pairs : List (A × A)) (update : A × A → A) (ok : A → Bool) :
    stage pairs update ok =
      pairs.mapM (fun p => if ok (update p) then some (update p) else none) := by
  induction pairs with
  | nil => rfl
  | cons p ps ih =>
    cases h : ok (update p) <;> cases tail : ps.all (fun q => ok (update q)) <;>
      simp [stage, h, tail, ← ih]

theorem rejected_column (pairs : List (A × A)) (update : A × A → A) (ok : A → Bool) :
    stage pairs update ok = none ↔ ∃ p ∈ pairs, ok (update p) = false := by
  simp [stage, List.all_eq_true]

theorem rollback (xs ys : List A) (width : xs.length = ys.length)
    (update : A × A → A) (ok : A → Bool) (old next : B)
    (i : Nat) (inside : i < xs.length) (bad : ok (update (xs[i], ys[i]'(by omega))) = false) :
    ((stage (xs.zip ys) update ok).map fun values => (next, values)).getD (old, xs) =
      (old, xs) := by
  have pos : i < (xs.zip ys).length := by rw [List.length_zip]; omega
  have fail := (rejected_column (xs.zip ys) update ok).mpr
    ⟨_, List.getElem_mem pos, by simpa using bad⟩
  rw [fail]
  rfl

end RegressionCheckpoint
