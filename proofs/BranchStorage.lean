import IndicatorRows

namespace BranchStorage

open IndicatorRows (Entry Site component)

-- One active output, including width zero. Entries have local coordinates.
-- A dense table may omit zero cells here: its footprint is always full.
-- A sparse table lists every stored position before any reduction.
structure Block where
  width : Nat
  sparse : Bool
  entries : List Entry
  weight : Rat

def span (bs : List Block) := (bs.map Block.width).sum
def charge (rows : Nat) (b : Block) :=
  if b.sparse then b.entries.length else rows * b.width
def stored (rows : Nat) (bs : List Block) := (bs.map (charge rows)).sum

-- A single pass can count each branch before it is assembled. The last
-- flag also gives the union's policy, independent of the column cutoff.
structure Totals where
  used : Nat
  area : Nat
  anySparse : Bool

def add (rows : Nat) (t : Totals) (b : Block) : Totals :=
  ⟨t.used + charge rows b, t.area + rows * b.width, t.anySparse || b.sparse⟩

def count (rows : Nat) (bs : List Block) := bs.foldl (add rows) ⟨0, 0, false⟩

private theorem scan (rows : Nat) (bs : List Block) (t : Totals) :
    bs.foldl (add rows) t =
      ⟨t.used + stored rows bs, t.area + rows * span bs, t.anySparse || bs.any Block.sparse⟩ := by
  induction bs generalizing t with
  | nil => simp [stored, span]
  | cons b bs ih =>
    rw [List.foldl_cons, ih]
    simp [add, stored, span, Nat.mul_add, Nat.add_assoc, Bool.or_assoc]

theorem original_counts (rows : Nat) (bs : List Block) :
    count rows bs = ⟨stored rows bs, rows * span bs, bs.any Block.sparse⟩ := by
  simp [count, scan]

theorem union_sparse (rows : Nat) (bs : List Block) :
    (count rows bs).anySparse ↔ ∃ b ∈ bs, b.sparse := by
  rw [original_counts]
  exact List.any_eq_true

private theorem sum_perm {a b : List Block} (h : a.Perm b) (f : Block → Nat) :
    (a.map f).sum = (b.map f).sum := by
  rw [List.sum_eq_foldl, List.sum_eq_foldl]
  exact (h.map f).foldl_eq' (by intros; omega) _

theorem count_perm (rows : Nat) {a b : List Block} (h : a.Perm b) :
    count rows a = count rows b := by
  rw [original_counts, original_counts, stored, stored, span, span,
    sum_perm h, sum_perm h, h.any_eq]

-- The Python division and scalar comparison are left abstract. In
-- particular an np.float16 threshold may narrow a Python float.
def columns (below : Nat → Nat → Bool) (t : Totals) :=
  t.anySparse && decide (0 < t.area) && below t.used t.area

theorem fitted_cut (below : Nat → Nat → Bool) (rows : Nat) (bs : List Block) :
    columns below (count rows bs) ↔
      (∃ b ∈ bs, b.sparse) ∧ 0 < rows * span bs ∧ below (stored rows bs) (rows * span bs) := by
  simp [columns, original_counts, List.any_eq_true, and_assoc]

theorem empty_output (below : Nat → Nat → Bool) (rows : Nat) (bs : List Block)
    (empty : span bs = 0) :
    columns below (count rows bs) = false := by
  simp [columns, original_counts, empty]

-- Compare the ideal rational decision to an integer budget. Equality
-- gives dense output even if every sparse branch contains stored zeros.
def ratio (n d used area : Nat) := decide ((used : Rat) / area < (n : Rat) / d)

theorem exact_cut {n d : Nat} (positive : 0 < d) (t : Totals) :
    columns (ratio n d) t ↔ t.anySparse ∧ t.used * d < t.area * n := by
  by_cases area : 0 < t.area
  · simp only [columns, ratio, Bool.and_eq_true, decide_eq_true_eq, area, and_true]
    rw [Rat.div_lt_iff (Rat.natCast_pos.mpr area), Rat.mul_comm ((n : Rat) / d),
      Rat.div_def, ← Rat.mul_assoc, ← Rat.div_def, Rat.lt_div_iff (Rat.natCast_pos.mpr positive),
      ← Rat.natCast_mul, ← Rat.natCast_mul, Rat.natCast_lt_natCast]
  · simp [columns, show t.area = 0 by omega]

-- Even a dense column of zeros consumes the entire additional budget.
theorem dense_padding {n d : Nat} (positive : 0 < d) (unit : n ≤ d)
    (rows : Nat) (bs : List Block) (b : Block) (dense : b.sparse = false)
    (after : columns (ratio n d) (count rows (bs ++ [b]))) :
    columns (ratio n d) (count rows bs) := by
  rw [exact_cut positive, original_counts] at after ⊢
  simp only [stored, span, List.map_append, List.sum_append, List.map_singleton,
    List.sum_singleton, List.any_append, List.any_cons, List.any_nil, dense, Bool.or_false,
    Nat.mul_add, Nat.add_mul] at after
  have full : charge rows b = rows * b.width := by simp [charge, dense]
  rw [full] at after
  have := Nat.mul_le_mul_left (rows * b.width) unit
  exact ⟨after.1, by simp only [stored, span]; omega⟩

-- Consolidating a run, or discarding an explicit zero, removes positions.
-- Characterize exactly when counting afterwards would change the output.
theorem early_reduction {n d : Nat} (positive : 0 < d)
    (rows : Nat) (bs : List Block) (b : Block) (sparse : b.sparse)
    (kept : List Entry) :
    let reduced := { b with entries := kept }
    let budget := rows * (b.width + span bs) * n
    (columns (ratio n d) (count rows (reduced :: bs)) ∧
      ¬ columns (ratio n d) (count rows (b :: bs))) ↔
      (kept.length + stored rows bs) * d < budget ∧
        budget ≤ (b.entries.length + stored rows bs) * d := by
  dsimp only
  rw [exact_cut positive, exact_cut positive, original_counts, original_counts]
  simp [stored, span, charge, sparse]

end BranchStorage
