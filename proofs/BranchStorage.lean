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

-- Arithmetic is exact here. The same coordinate can occur repeatedly,
-- and the value at a coordinate is the sum of all its contributions.
def place (base : Nat) (w : Rat) (es : List Entry) : List Entry :=
  es.map fun ((r, c), v) => ((r, base + c), w * v)

def assemble (base : Nat) : List Block → List Entry
  | [] => []
  | b :: bs => place base b.weight b.entries ++ assemble (base + b.width) bs

def valid (bs : List Block) :=
  ∀ b ∈ bs, ∀ e ∈ b.entries, e.1.2 < b.width

private theorem append_value (p : Site) (a b : List Entry) :
    component p (a ++ b) = component p a + component p b := by
  simp [component]

private theorem cons_value (p q : Site) (v : Rat) (es : List Entry) :
    component p ((q, v) :: es) =
      if q = p then v + component p es else component p es := by
  by_cases eq : q = p <;> simp [component, eq]

-- This is placement of *stored* entries; even a zero weight retains their
-- positions. A dense block need not physically store its zeros in CSR.
theorem stored_sites (base : Nat) (w : Rat) (es : List Entry) :
    (place base w es).map Prod.fst = es.map (fun e => (e.1.1, base + e.1.2)) := by
  simp [place, Function.comp_def]

theorem placed_value (base r c : Nat) (w : Rat) (es : List Entry) :
    component (r, base + c) (place base w es) = w * component (r, c) es := by
  induction es with
  | nil => simp [place, component, Rat.mul_zero]
  | cons e es ih =>
    obtain ⟨⟨i, j⟩, x⟩ := e
    change component _ (((i, base+j), w*x) :: place base w es) = _
    rw [cons_value, cons_value (r, c), ih]
    simp only [Prod.mk.injEq, Nat.add_left_cancel_iff]
    split <;> simp [Rat.mul_add]

-- The reduction replaces a run with one entry; stored zero at that
-- position is not the same as dropping the position from the count.
theorem combined_run (p : Site) (r c base : Nat) (w x : Rat)
    (xs : List Rat) (left right : List Entry) :
    component (r, base+c) (place base w (left ++ (x :: xs).map (p, ·) ++ right)) =
      component (r, base+c) (place base w (left ++ [(p, (x :: xs).sum)] ++ right)) := by
  have zeros (n : Nat) : component (r,c) (List.replicate n (p, 0)) = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, cons_value, ih]; simp [Rat.zero_add]
  rw [placed_value, placed_value, IndicatorRows.combine_run]
  simp only [append_value, cons_value, zeros]
  rfl

theorem join_append (base : Nat) (a b : List Block) :
    assemble base (a ++ b) = assemble base a ++ assemble (base + span a) b := by
  induction a generalizing base with
  | nil => simp [assemble, span]
  | cons x xs ih =>
    simp [assemble, ih, span, Nat.add_assoc]

theorem inside_span (base : Nat) {bs : List Block} (ok : valid bs)
    (e : Entry) (live : e ∈ assemble base bs) :
    base ≤ e.1.2 ∧ e.1.2 < base + span bs := by
  induction bs generalizing base with
  | nil => simp [assemble] at live
  | cons b bs ih =>
    have total : span (b :: bs) = b.width + span bs := by simp [span]
    rw [total]
    rw [assemble, List.mem_append] at live
    rcases live with first | later
    · obtain ⟨⟨⟨i,j⟩, v⟩, hit, rfl⟩ := List.mem_map.mp first
      have bound : j < b.width := ok b List.mem_cons_self _ hit
      dsimp
      omega
    · have := ih (base + b.width) (fun y hy => ok y (List.mem_cons_of_mem _ hy)) later
      omega

private theorem outside (base r c : Nat) {bs : List Block} (ok : valid bs)
    (apart : c < base ∨ base + span bs ≤ c) :
    component (r,c) (assemble base bs) = 0 := by
  have empty : ((assemble base bs).filter (fun e => e.1 == (r,c))) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro e he eq
    have := inside_span base ok e he
    rw [eq_of_beq eq] at this
    dsimp at this
    omega
  simp [component, empty]

-- Prefix and suffix can have arbitrary values and weights. Only local
-- column bounds are needed to exclude their contributions.
theorem weighted_cell (left right : List Block) (b : Block) (r c : Nat)
    (ok : valid (left ++ b :: right)) (inside : c < b.width) :
    component (r, span left + c) (assemble 0 (left ++ b :: right)) =
      b.weight * component (r,c) b.entries := by
  have pre : valid left := fun y hy => ok y (List.mem_append_left _ hy)
  have post : valid right :=
    fun y hy => ok y (List.mem_append_right _ (List.mem_cons_of_mem _ hy))
  rw [join_append, Nat.zero_add, assemble, append_value, append_value,
    outside _ _ _ pre (by omega), outside _ _ _ post (by omega), placed_value,
    Rat.zero_add, Rat.add_zero]

theorem fitted_cell {ws : List Nat} {bs : List Block} (ok : valid bs)
    (widths : bs.map Block.width = ws) {i : Nat} {b : Block} (hit : bs[i]? = some b)
    (r c : Nat) (inside : c < b.width) :
    component (r, BranchLayout.start ws i + c) (assemble 0 bs) =
      b.weight * component (r,c) b.entries := by
  obtain ⟨index, eq⟩ := List.getElem?_eq_some_iff.mp hit
  have split := List.take_append_drop i bs
  rw [List.drop_eq_getElem_cons index, eq] at split
  have offset : BranchLayout.start ws i = span (bs.take i) := by
    rw [BranchLayout.start, ← widths, ← List.map_take, span]
  rw [offset]
  have read := weighted_cell (bs.take i) (bs.drop (i+1)) b r c (by rw [split]; exact ok) inside
  rw [split] at read
  exact read

theorem zero_then_raw (left right : List Block) (zero raw : Block)
    (off : zero.weight = 0) (unit : raw.weight = 1)
    (ok : valid (left ++ zero :: raw :: right)) (r : Nat) :
    let result := assemble 0 (left ++ zero :: raw :: right)
    (∀ j < zero.width, component (r, span left + j) result = 0) ∧
    (∀ j < raw.width, component (r, span left + zero.width + j) result =
      component (r,j) raw.entries) := by
  constructor
  · intro j hj
    rw [weighted_cell _ _ _ _ _ ok hj, off, Rat.zero_mul]
  · intro j hj
    have read := weighted_cell (left ++ [zero]) right raw r j (by simpa using ok) hj
    simpa [span, unit, Rat.one_mul] using read

-- Validate representability from the two endpoints in unbounded integers.
-- Both weight signs and unsigned inputs with negative weights are allowed.
theorem product_range (lo hi k first last : Int) (ordered : lo ≤ hi) :
    (∀ v, lo ≤ v → v ≤ hi → first ≤ k*v ∧ k*v ≤ last) ↔
      first ≤ k*lo ∧ k*lo ≤ last ∧ first ≤ k*hi ∧ k*hi ≤ last := by
  constructor
  · intro all
    exact ⟨(all lo (by omega) ordered).1, (all lo (by omega) ordered).2, all hi ordered (by omega)⟩
  · intro ends v lower upper
    by_cases sign : 0 ≤ k
    · have := Int.mul_le_mul_of_nonneg_left lower sign
      have := Int.mul_le_mul_of_nonneg_left upper sign
      omega
    · have := Int.mul_le_mul_of_nonpos_left (show k ≤ 0 by omega) lower
      have := Int.mul_le_mul_of_nonpos_left (show k ≤ 0 by omega) upper
      omega

end BranchStorage
