import RowUnits
import WindowGrid

namespace KernelBands

open SparseVariance (Ordered Row)

-- The Python names use pairs of bands; the native transform instead
-- recovers the harmonic and its parity from a single quotient.
inductive Band where
  | root
  | cosine (k : Nat)
  | sine (k : Nat)

def label (b : Nat) : Band :=
  if b = 0 then .root
  else if b % 2 = 1 then .cosine ((b+1)/2) else .sine ((b+1)/2)

def names (steps : Nat) :=
  Band.root :: (List.range (steps-1)).flatMap (fun i => [.cosine (i+1), .sine (i+1)])

theorem band_order (steps : Nat) (pos : 0 < steps) :
    names steps = (List.range (2*steps-1)).map label := by
  cases steps with
  | zero => omega
  | succ n =>
    clear pos
    induction n with
    | zero => rfl
    | succ n ih =>
      have odd : label (2*(n+1)-1) = .cosine (n+1) := by
        rw [label, ite_eq_right (by omega), ite_eq_left (by omega)]
        congr 1; omega
      have even : label (2*(n+1)-1+1) = .sine (n+1) := by
        rw [label, ite_eq_right (by omega), ite_eq_right (by omega)]
        congr 1; omega
      rw [show 2*(n+1+1)-1 = 2*(n+1)-1+1+1 by omega, List.range_succ,
        List.range_succ (n := 2*(n+1)-1), List.map_append, List.map_append, ← ih]
      simp [names, List.range_succ (n := n), odd, even]

theorem named_cell {steps width b j : Nat} (pos : 0 < steps) (hb : b < 2*steps-1)
    (hj : j < width) (feature : Nat → String) :
    let out := (names steps).flatMap fun band =>
      (List.range width).map fun k => (feature k, band)
    out[b*width+j]? = some (feature j, label b) := by
  simp only [band_order steps pos, List.flatMap_map]
  exact WindowGrid.block_cell hb hj (fun a k => (feature k, label a))

-- A direct sparse implementation, visiting only stored coordinates in
-- each band. Evaluating the supplied term is outside the layout proof.
abbrev Term := Nat → Rat → Rat

def block (term : Term) (width : Nat) (row : Row Rat) (b : Nat) :=
  (row.filter fun e => term b e.2 != 0).map fun e => (b*width + e.1, term b e.2)

def expand (term : Term) (width bands : Nat) (row : Row Rat) :=
  (List.range bands).flatMap (block term width row)

variable {width bands b j : Nat} {row : Row Rat}

private theorem stored {x : Rat} (sorted : Ordered row) :
    (j,x) ∈ row ↔ row.lookup j = some x := by
  rw [List.mem_iff_append, List.lookup_eq_some_iff]
  constructor
  · rintro ⟨pre, post, rfl⟩
    refine ⟨pre, post, rfl, ?_⟩
    intro p hp
    have lt : p.1 < j := (List.pairwise_append.mp sorted).2.2 p hp (j,x) List.mem_cons_self
    simp [Nat.ne_of_gt lt]
  · rintro ⟨pre, post, eq, _⟩
    exact ⟨pre, post, eq⟩

theorem canonical (term : Term) (bands : Nat) (sorted : Ordered row)
    (bound : ∀ e ∈ row, e.1 < width) :
    Ordered (expand term width bands row) ∧
      ∀ e ∈ expand term width bands row, e.1 < bands*width := by
  constructor
  · apply List.pairwise_flatMap.mpr
    constructor
    · intro k _
      apply List.pairwise_map.mpr
      exact (sorted.filter _).imp fun h => Nat.add_lt_add_left h _
    · apply List.pairwise_lt_range.imp
      intro a b lt u hu v hv
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hu
      obtain ⟨q, _, rfl⟩ := List.mem_map.mp hv
      exact Nat.lt_of_lt_of_le (WindowGrid.address lt (bound p (List.mem_filter.mp hp).1)).1
        (Nat.le_add_right _ _)
  · intro e he
    obtain ⟨k, hk, hit⟩ := List.mem_flatMap.mp he
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hit
    exact (WindowGrid.address (List.mem_range.mp hk) (bound p (List.mem_filter.mp hp).1)).1

theorem sparse_band (term : Term) (zero : ∀ k, term k 0 = 0)
    (sorted : Ordered row) (bound : ∀ e ∈ row, e.1 < width)
    (hb : b < bands) (hj : j < width) (v : Rat) :
    (b*width+j,v) ∈ expand term width bands row ↔
      v ≠ 0 ∧ v = term b ((row.lookup j).getD 0) := by
  constructor
  · intro hit
    obtain ⟨k, _, mem⟩ := List.mem_flatMap.mp hit
    obtain ⟨⟨l,x⟩, active, eq⟩ := List.mem_map.mp mem
    obtain ⟨atRow, nz⟩ := List.mem_filter.mp active
    have slot := (CrossFit.member_column _ _ _ _ hb hj).2 k l (bound _ atRow)
    obtain ⟨rfl, rfl⟩ := slot.mp (congrArg Prod.fst eq)
    have value : term k x = v := congrArg Prod.snd eq
    rw [← value, (stored sorted).mp atRow]
    exact ⟨bne_iff_ne.mp nz, rfl⟩
  · rintro ⟨nz, rfl⟩
    cases read : row.lookup j with
    | none => simp [read, zero] at nz
    | some x =>
      refine List.mem_flatMap.mpr ⟨b, List.mem_range.mpr hb, ?_⟩
      refine List.mem_map.mpr ⟨(j,x), List.mem_filter.mpr ⟨(stored sorted).mpr read, ?_⟩, rfl⟩
      simpa [read] using nz

theorem dense_agreement (term : Term) (zero : ∀ k, term k 0 = 0)
    (sorted : Ordered row) (bound : ∀ e ∈ row, e.1 < width)
    (hb : b < bands) (hj : j < width) :
    let source := fun k => (row.lookup k).getD 0
    let full := WindowGrid.emit bands width (fun a k => term a (source k))
    let csr := expand term width bands row
    full[b*width+j]? = some ((csr.lookup (b*width+j)).getD 0) := by
  dsimp only
  rw [WindowGrid.block_cell hb hj]
  have hit (v : Rat) := (stored (j := b*width+j) (x := v) (canonical term bands sorted bound).1).symm.trans
    (sparse_band term zero sorted bound hb hj v)
  cases h : (expand term width bands row).lookup (b*width+j) with
  | some v => exact congrArg some ((hit v).mp h).2.symm
  | none =>
    apply Classical.byContradiction
    intro bad
    have ne : term b ((row.lookup j).getD 0) ≠ 0 := by simpa using bad
    have := (hit _).mpr ⟨ne, rfl⟩
    simp [h] at this

-- The Fourier map of a sparse input needs the feature of a zero, not
-- necessarily zero. Pair each logical slot with its sampled weight.
abbrev Coordinate := Option Rat × Rat
def direct (f : Rat → Rat) (xs : List Coordinate) :=
  (xs.map fun e => f (e.1.getD 0) * e.2).sum

def deviations (f : Rat → Rat) (xs : List Coordinate) :=
  (xs.filterMap fun e => e.1.map fun x => (f x - f 0) * e.2).sum

theorem implicit_baseline (f : Rat → Rat) (xs : List Coordinate) :
    deviations f xs + (xs.map Prod.snd).sum * f 0 = direct f xs := by
  induction xs with
  | nil => simp [deviations, direct, Rat.add_zero]
  | cons e xs ih =>
    obtain ⟨slot,w⟩ := e
    unfold deviations direct at *
    cases slot <;> simp only [List.filterMap_cons, Option.map_none, Option.map_some,
      List.map_cons, List.sum_cons, Option.getD_none, Option.getD_some] <;> grind

theorem skip_baseline (f : Rat → Rat) (xs : List Coordinate) :
    deviations f xs = direct f xs ↔ (xs.map Prod.snd).sum = 0 ∨ f 0 = 0 := by
  rw [← implicit_baseline, ← Rat.mul_eq_zero]
  grind

theorem plain_phase (xs : List Coordinate) (offset : Rat) :
    (xs.filterMap fun e => e.1.map fun x => x * e.2).sum + offset = direct id xs + offset := by
  have eq := (skip_baseline id xs).mpr (.inr rfl)
  simpa [deviations, show ∀ x : Rat, x - 0 = x by intro; grind] using congrArg (· + offset) eq

theorem log_domain (x s : Rat) : 0 < x + s ↔ -s < x := by grind

theorem half_shift (log : Rat → Rat)
    (twice : ∀ x, 0 < x → log (x+x) = log x + log 2)
    (x s : Rat) (ok : 0 < x+s) :
    log (x/2 + s/2) + log 2 = log (x+s) := by
  have double : x/2 + s/2 + (x/2 + s/2) = x+s := by
    have a := Rat.div_mul_cancel (a := x) (by decide : (2 : Rat) ≠ 0)
    have b := Rat.div_mul_cancel (a := s) (by decide : (2 : Rat) ≠ 0)
    grind
  rw [← twice _ (by grind), double]

-- Inferred radial variance uses all cells, including absent zeros.
-- A single change of units and a common origin precede both passes.
def change (d o : Rat) (xs : List Rat) := xs.map fun x => x/d-o
def mean (xs : List Rat) := xs.sum / xs.length
def scatter (xs : List Rat) := (xs.map fun x => (x - mean xs)*(x - mean xs)).sum

theorem changed_sum (d o : Rat) (xs : List Rat) :
    (change d o xs).sum = xs.sum / d - xs.length * o := by
  induction xs with
  | nil => simp [change, Rat.div_def, Rat.sub_self]
  | cons x xs ih =>
    unfold change at *
    simp only [List.map_cons, List.sum_cons, List.length_cons, Rat.natCast_add,
      Rat.natCast_ofNat, Rat.div_def] at ih ⊢
    grind

theorem changed_mean (d o : Rat) {xs : List Rat} (has : xs ≠ []) :
    mean (change d o xs) = mean xs / d - o := by
  have nz : (xs.length : Rat) ≠ 0 := by simpa using has
  have := Rat.mul_inv_cancel _ nz
  rw [mean, changed_sum, change, List.length_map, mean]
  simp only [Rat.div_def]
  grind

theorem changed_scatter (d o : Rat) (xs : List Rat) :
    scatter (change d o xs) = scatter xs / d / d := by
  by_cases empty : xs = []
  · simp [empty, scatter, change, Rat.div_def]
  rw [scatter, changed_mean d o empty, change, List.map_map, scatter]
  clear empty
  generalize mean xs = m
  induction xs with
  | nil => simp [Rat.div_def]
  | cons x xs ih =>
    simp only [List.map_cons, Function.comp_apply, List.sum_cons, Rat.div_def] at ih ⊢
    grind

theorem inferred_gamma (n d o : Rat) (unit : d ≠ 0) (xs : List Rat) :
    n / scatter (change d o xs) / d / d = n / scatter xs := by
  rw [changed_scatter]
  simp only [Rat.div_def, Rat.inv_mul_rev, Rat.inv_inv]
  have := Rat.mul_inv_cancel _ unit
  grind

theorem frequency_units (freq d x draw : Rat) (unit : d ≠ 0) :
    (x*d) * ((freq/d)*draw) = x * (freq*draw) := by
  have := Rat.div_mul_cancel (a := freq) unit
  grind

theorem missing_squares (m : Rat) (xs : RowUnits.Slots) :
    let squares := fun (ys : List Rat) => (ys.map fun v => (v-m)*(v-m)).sum
    squares (RowUnits.stored xs) + (xs.countP Option.isNone : Rat)*m*m =
      squares (RowUnits.dense xs) := by
  induction xs with
  | nil => simp [RowUnits.stored, RowUnits.dense, Rat.add_zero]
  | cons v xs ih =>
    cases v <;> simp [RowUnits.stored, RowUnits.dense, Rat.natCast_add] at ih ⊢ <;> grind

end KernelBands
