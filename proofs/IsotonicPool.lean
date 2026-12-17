import Normalization

namespace IsotonicPool

-- IDs are in increasing score order, one per distinct location after
-- removing zero weights and grouping ties. Keep the lists of IDs as
-- witnesses for the endpoints and summaries of each live block.
abbrev Block := List Nat
abbrev Values := Nat → Rat

def mass (w : Values) (b : Block) := (b.map w).sum
def total (w y : Values) (b : Block) := (b.map fun i => w i * y i).sum
def level (w y : Values) (b : Block) := total w y b / mass w b
def Ordered (z : Values) (b : Block) := b.Pairwise fun i j => z i ≤ z j
def Positive (w : Values) (b : Block) := ∀ i ∈ b, 0 < w i

variable {w y z : Values} {a b : Block}

private theorem mass_append (w : Values) (a b : Block) :
    mass w (a ++ b) = mass w a + mass w b := by simp [mass, List.sum_append]

private theorem total_append (w y : Values) (a b : Block) :
    total w y (a ++ b) = total w y a + total w y b := by simp [total, List.sum_append]

private theorem balance (pos : 0 < mass w b) (y : Values) :
    level w y b * mass w b = total w y b := Rat.div_mul_cancel (Rat.ne_of_gt pos)

private theorem constant (w : Values) (b : Block) (c : Rat) :
    total w (fun _ => c) b = c * mass w b := by
  induction b with
  | nil => simp [total, mass]
  | cons i b ih =>
    simp only [total, mass, List.map_cons, List.sum_cons] at *
    grind

private theorem compare_total (pos : Positive w b) (le : ∀ i ∈ b, y i ≤ z i) :
    total w y b ≤ total w z b := by
  induction b with
  | nil => exact Rat.le_refl
  | cons i b ih =>
    have first := Rat.mul_le_mul_of_nonneg_left (le i List.mem_cons_self)
      (Rat.le_of_lt (pos i List.mem_cons_self))
    have rest := ih (fun j hj => pos j (List.mem_cons_of_mem _ hj))
      (fun j hj => le j (List.mem_cons_of_mem _ hj))
    simp only [total, List.map_cons, List.sum_cons] at rest ⊢
    grind

-- Any feasible alternative is also ordered on average across the join.
theorem ordered_averages (pa : Positive w a) (pb : Positive w b)
    (ma : 0 < mass w a) (mb : 0 < mass w b) (order : Ordered z (a ++ b)) :
    level w z a ≤ level w z b := by
  have across := (List.pairwise_append.mp order).2.2
  apply Rat.le_of_mul_le_mul_right _ ma
  rw [balance ma, ← constant]
  apply compare_total pa
  intro i hi
  apply Rat.le_of_mul_le_mul_right _ mb
  rw [balance mb, ← constant]
  exact compare_total pb (across i hi)

-- The weighted blend in Block::merge and a fresh reduction over both
-- intervals have the same rational height. This includes equal heights.
theorem merged_level (ma : 0 < mass w a) (mb : 0 < mass w b) (y : Values) :
    level w y (a ++ b) = level w y a +
      (level w y b - level w y a) * (mass w b / (mass w a + mass w b)) := by
  have pos : 0 < mass w a + mass w b := by grind
  have eq := balance (b := a ++ b) (by rw [mass_append]; exact pos) y
  rw [mass_append, total_append] at eq
  have l := balance ma y
  have r := balance mb y
  have cancel := Rat.div_mul_cancel (a := mass w b) (Rat.ne_of_gt pos)
  have scaled := congrArg (fun t => (level w y b - level w y a) * t) cancel
  have same : level w y (a ++ b) * (mass w a + mass w b) =
      (level w y a + (level w y b - level w y a) * (mass w b / (mass w a + mass w b))) *
        (mass w a + mass w b) := by grind
  simpa only [Rat.mul_div_cancel (Rat.ne_of_gt pos)] using
    congrArg (· / (mass w a + mass w b)) same

-- A certificate for arbitrary ordered competitors. A constant fit on
-- this block has nonpositive residual dot product with each competitor.
structure Certified (w y : Values) (b : Block) : Prop where
  weights : Positive w b
  pos : 0 < mass w b
  residual : ∀ z, Ordered z b →
    total w (fun i => y i * z i) b ≤ level w y b * total w z b

private theorem point (i : Nat) (positive : 0 < w i) (y : Values) : Certified w y [i] := by
  have m : 0 < mass w [i] := by simpa [mass, Rat.add_zero]
  refine ⟨by simpa [Positive], m, fun z _ => ?_⟩
  have eq := congrArg (· * z i) (balance m y)
  simp only [total, mass, List.map_cons, List.sum_cons, List.map_nil, List.sum_nil,
    Rat.add_zero] at eq ⊢
  grind

private theorem merge_bound (l r c m n p q : Rat) (left : 0 < m) (right : 0 < n)
    (violation : r ≤ l) (balanced : c * (m+n) = l*m + r*n) (across : p ≤ q) :
    l * (p*m) + r * (q*n) ≤ c * (p*m + q*n) := by
  have upper : c ≤ l := by
    apply Rat.le_of_mul_le_mul_right _ (show 0 < m+n by grind)
    have := Rat.mul_le_mul_of_nonneg_right violation (Rat.le_of_lt right)
    grind
  have shift := Rat.mul_nonneg (show 0 ≤ l-c by grind) (Rat.le_of_lt left)
  have := Rat.mul_le_mul_of_nonneg_right across shift
  have := congrArg (· * q) balanced
  grind

-- Removing a violating boundary preserves the certificate. The proof
-- uses the ordering of the competing values, not of the observations.
theorem merge_certificate (l : Certified w y a) (r : Certified w y b)
    (violation : level w y b ≤ level w y a) : Certified w y (a ++ b) := by
  have pos : 0 < mass w (a ++ b) := by
    rw [mass_append]
    have := l.pos
    have := r.pos
    grind
  refine ⟨List.forall_mem_append.mpr ⟨l.weights, r.weights⟩, pos, fun z order => ?_⟩
  obtain ⟨lo, hi, _⟩ := List.pairwise_append.mp order
  have left := l.residual z lo
  have right := r.residual z hi
  have eq := balance pos y
  rw [mass_append, total_append, ← balance l.pos, ← balance r.pos] at eq
  have combined := merge_bound _ _ _ _ _ _ _ l.pos r.pos violation eq
    (ordered_averages l.weights r.weights l.pos r.pos order)
  rw [balance l.pos, balance r.pos] at combined
  rw [total_append, total_append]
  exact Rat.le_trans (by grind) combined

-- Top of the Rust stack is the head here. Popping drops one boundary,
-- and a strict step in the correct direction stops the inner loop.
def push (w y : Values) : List Block → Block → List Block
  | [], next => [next]
  | last :: rest, next =>
    if level w y last < level w y next then next :: last :: rest
    else push w y rest (last ++ next)

def solve (w y : Values) (ids : Block) :=
  (ids.foldl (fun stack i => push w y stack [i]) []).reverse

theorem push_rows (w y : Values) (stack : List Block) (next : Block) :
    (push w y stack next).reverse.flatten = stack.reverse.flatten ++ next := by
  induction stack generalizing next with
  | nil => simp [push]
  | cons last rest ih =>
    rw [push]
    split
    · simp only [List.reverse_cons, List.flatten_append, List.flatten_cons, List.flatten_nil,
        List.append_nil]
    · rw [ih]
      simp

def Invariant (w y : Values) (stack : List Block) :=
  stack.Pairwise (fun later earlier => level w y earlier < level w y later) ∧
    ∀ b ∈ stack, Certified w y b

theorem push_invariant {stack : List Block} (inv : Invariant w y stack)
    (new : Certified w y b) : Invariant w y (push w y stack b) := by
  induction stack generalizing b with
  | nil => simp [Invariant, push, new]
  | cons last rest ih =>
    obtain ⟨order, good⟩ := inv
    obtain ⟨lt, tail⟩ := List.pairwise_cons.mp order
    obtain ⟨left, valid⟩ := List.forall_mem_cons.mp good
    rw [push]
    split
    · rename_i step
      refine ⟨List.pairwise_cons.mpr ⟨?_, order⟩, List.forall_mem_cons.mpr ⟨new, good⟩⟩
      rw [List.forall_mem_cons]
      refine ⟨step, fun x hx => ?_⟩
      have := lt x hx
      grind
    · rename_i violation
      exact ih ⟨tail, valid⟩ (merge_certificate left new (Rat.not_lt.mp violation))

theorem final_stack (y : Values) (pos : Positive w b) :
    (solve w y b).flatten = b ∧
      (solve w y b).Pairwise (fun l r => level w y l < level w y r) ∧
      ∀ block ∈ solve w y b, Certified w y block := by
  have scan (ids : Block) (weights : Positive w ids) (stack : List Block)
      (inv : Invariant w y stack) :
      let out := ids.foldl (fun st i => push w y st [i]) stack
      out.reverse.flatten = stack.reverse.flatten ++ ids ∧ Invariant w y out := by
    induction ids generalizing stack with
    | nil => simp [inv]
    | cons i ids ih =>
      obtain ⟨hi, tail⟩ := List.forall_mem_cons.mp weights
      obtain ⟨eq, valid⟩ := ih tail _ (push_invariant inv (point i hi y))
      rw [push_rows, List.append_assoc] at eq
      exact ⟨eq, valid⟩
  obtain ⟨eq, order, good⟩ := scan b pos [] (by simp [Invariant])
  exact ⟨by simpa [solve] using eq, List.pairwise_reverse.mpr order,
    fun _ h => good _ (List.mem_reverse.mp h)⟩

-- Expand each final interval back onto its IDs, before optional clipping
-- and interpolation. This also specifies the ordered projection's output.
def assign (z : Values) (ids : Block) := ids.map fun i => (i, z i)
def plateau (w y : Values) (b : Block) := assign (fun _ => level w y b) b
def output (w y : Values) (ids : Block) := (solve w y ids).flatMap (plateau w y)

theorem ordered_output (pos : Positive w b) (y : Values) :
    (output w y b).map Prod.fst = b ∧
      (output w y b).Pairwise (fun l r => l.2 ≤ r.2) := by
  obtain ⟨ids, order, _⟩ := final_stack y pos
  constructor
  · simpa [output, List.map_flatMap, plateau, assign, Function.comp_def, List.flatMap_def] using ids
  · apply List.pairwise_flatMap.mpr
    constructor
    · intro block _
      rw [plateau, assign, List.pairwise_map]
      exact List.pairwise_of_forall (fun _ _ => Rat.le_refl)
    · refine order.imp ?_
      intro l r lt x hx z hz
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hz
      exact Rat.le_of_lt lt

def loss (w y : Values) (xs : List (Nat × Rat)) :=
  (xs.map fun p => w p.1 * ((y p.1 - p.2) * (y p.1 - p.2))).sum

private theorem loss_append (w y : Values) (xs ys : List (Nat × Rat)) :
    loss w y (xs ++ ys) = loss w y xs + loss w y ys := by simp [loss, List.sum_append]

private theorem excess (w y z : Values) (b : Block) (c : Rat) :
    loss w y (assign (fun _ => c) b) + loss w (fun _ => c) (assign z b) =
      loss w y (assign z b) + 2 * (total w (fun i => y i * z i) b - c * total w z b +
        c * (c * mass w b - total w y b)) := by
  induction b with
  | nil => simp [loss, assign, total, mass]; grind
  | cons i b ih =>
    simp only [loss, assign, mass, total, List.map_cons, List.sum_cons] at ih ⊢
    grind

-- A stronger inequality than minimality: every competitor pays at
-- least the entire weighted squared distance from this plateau.
theorem plateau_fit (good : Certified w y b) (order : Ordered z b) :
    loss w y (plateau w y b) + loss w (fun _ => level w y b) (assign z b) ≤
      loss w y (assign z b) := by
  rw [plateau, excess, balance good.pos]
  have := good.residual z order
  grind

private theorem loss_nonnegative (pos : Positive w b) (y z : Values) :
    0 ≤ loss w y (assign z b) := by
  induction b with
  | nil => exact Rat.le_refl
  | cons i b ih =>
    obtain ⟨hi, tail⟩ := List.forall_mem_cons.mp pos
    have square (x : Rat) : 0 ≤ x * x := by
      rcases Rat.le_total (a := 0) (b := x) with h | h
      · exact Rat.mul_nonneg h h
      · have hn : 0 ≤ -x := by grind
        have := Rat.mul_nonneg hn hn
        grind
    exact Rat.add_nonneg (Rat.mul_nonneg (Rat.le_of_lt hi) (square _)) (ih tail)

-- All ordered fitted values are allowed as competitors. In particular
-- the bound does not assume that their plateaus match our boundaries.
theorem least_squares (pos : Positive w b) (y : Values) (order : Ordered z b) :
    loss w y (output w y b) ≤ loss w y (assign z b) := by
  have bound (stack : List Block) (good : ∀ block ∈ stack, Certified w y block)
      (sorted : Ordered z stack.flatten) :
      loss w y (stack.flatMap (plateau w y)) ≤ loss w y (assign z stack.flatten) := by
    induction stack with
    | nil => exact Rat.le_refl
    | cons block stack ih =>
      obtain ⟨first, rest⟩ := List.forall_mem_cons.mp good
      obtain ⟨lo, hi, _⟩ := List.pairwise_append.mp sorted
      have a := plateau_fit first lo
      have nonneg := loss_nonnegative first.weights (fun _ => level w y block) z
      have bnd := ih rest hi
      rw [List.flatMap_cons, loss_append, List.flatten_cons, show
        assign z (block ++ stack.flatten) = assign z block ++ assign z stack.flatten
        from List.map_append, loss_append]
      grind
  obtain ⟨ids, _, good⟩ := final_stack y pos
  have h := bound _ good (by rwa [ids])
  rwa [ids] at h

theorem weighted_sum (pos : Positive w b) (y : Values) :
    ((output w y b).map fun p => w p.1 * p.2).sum = total w y b := by
  have result (stack : List Block) (valid : ∀ block ∈ stack, Certified w y block) :
      ((stack.flatMap (plateau w y)).map fun p => w p.1 * p.2).sum =
        total w y stack.flatten := by
    induction stack with
    | nil => rfl
    | cons block stack ih =>
      obtain ⟨first, rest⟩ := List.forall_mem_cons.mp valid
      rw [List.flatMap_cons, List.map_append, List.sum_append, ih rest, List.flatten_cons,
        total_append, plateau, assign, List.map_map]
      have eq := (constant w block (level w y block)).trans (balance first.pos y)
      exact congrArg (· + total w y stack.flatten) eq
  obtain ⟨ids, _, valid⟩ := final_stack y pos
  have h := result _ valid
  rwa [ids] at h

-- All observations at a tied score must share one prediction c.
-- Replacing the tie by its mean and mass only removes a constant loss.
theorem tied_loss (w y : Values) (b : Block) (pos : 0 < mass w b) (c : Rat) :
    loss w y (assign (fun _ => c) b) =
      loss w y (plateau w y b) + mass w b * ((level w y b - c) * (level w y b - c)) := by
  have split (xs : Block) (m : Rat) :
      loss w y (assign (fun _ => c) xs) = loss w y (assign (fun _ => m) xs) +
        mass w xs * ((m-c)*(m-c)) + 2 * (m-c) * (total w y xs - m * mass w xs) := by
    induction xs with
    | nil => simp [loss, assign, mass, total]; grind
    | cons i xs ih =>
      simp only [loss, assign, mass, total, List.map_cons, List.sum_cons] at ih ⊢
      grind
  rw [split b (level w y b), balance pos, plateau]
  grind

-- For a one-vs-rest target each tied group carries just its original
-- labels. Count all positives, never the number of nonempty groups.
open Normalization (rate)

def sizes (groups : Nat → List Nat) : Values := fun i => (groups i).length
def rates (groups : Nat → List Nat) (key : Nat) : Values := fun i => rate key (groups i)

private theorem fraction (key : Nat) (xs : List Nat) :
    rate key xs = (xs.count key : Rat) / xs.length := by
  rw [rate, List.count_eq_countP, List.countP_eq_length_filter]

private theorem times_rows (key : Nat) (xs : List Nat) :
    rate key xs * xs.length = (xs.count key : Rat) := by
  by_cases empty : xs = []
  · subst xs
    simp [rate]
  rw [fraction, Rat.div_mul_cancel (Rat.ne_of_gt
    (Rat.natCast_pos.mpr (List.length_pos_iff.mpr empty)))]

theorem grouped_counts (groups : Nat → List Nat) (key : Nat) (ids : Block) :
    mass (sizes groups) ids = ((ids.flatMap groups).length : Rat) ∧
      total (sizes groups) (rates groups key) ids = ((ids.flatMap groups).count key : Rat) := by
  induction ids with
  | nil => simp [mass, total]
  | cons i ids ih =>
    obtain ⟨rows, ones⟩ := ih
    simp only [mass, total, List.map_cons, List.sum_cons, List.flatMap_cons,
      List.length_append, List.count_append, Rat.natCast_add] at rows ones ⊢
    rw [rows, ones, sizes, rates, Rat.mul_comm, times_rows]
    exact ⟨rfl, rfl⟩

theorem grouped_rate (groups : Nat → List Nat) (key : Nat) (ids : Block) :
    level (sizes groups) (rates groups key) ids = rate key (ids.flatMap groups) := by
  obtain ⟨rows, ones⟩ := grouped_counts groups key ids
  rw [level, rows, ones, fraction]

-- Unit-weight blocks are compared without ever dividing, even when
-- the two rounded heights would compare equal.
theorem count_order (key : Nat) (left right : List Nat)
    (l : left ≠ []) (r : right ≠ []) :
    left.count key * right.length < right.count key * left.length ↔
      rate key left < rate key right := by
  have pl := Rat.natCast_pos.mpr (List.length_pos_iff.mpr l)
  have pr := Rat.natCast_pos.mpr (List.length_pos_iff.mpr r)
  have clear (xs ys : List Nat) :
      rate key xs * ((xs.length : Rat) * ys.length) = ((xs.count key * ys.length : Nat) : Rat) := by
    rw [← Rat.mul_assoc, times_rows, Rat.natCast_mul]
  have positive := Rat.mul_pos pl pr
  rw [← Rat.natCast_lt_natCast, ← clear, ← clear, Rat.mul_comm (right.length : Rat)]
  exact ⟨fun h => Rat.lt_of_mul_lt_mul_right h (Rat.le_of_lt positive),
    fun h => Rat.mul_lt_mul_of_pos_right h positive⟩

theorem count_bounds (key : Nat) (left right : List Nat) (fits : left.length + right.length < 2^64) :
    left.count key + right.count key < 2^64 ∧
      left.count key * right.length < 2^128 ∧ right.count key * left.length < 2^128 := by
  have l : left.count key ≤ left.length := List.count_le_length
  have r : right.count key ≤ right.length := List.count_le_length
  have safe (x y : Nat) (a : x < 2^64) (b : y < 2^64) : x * y < 2^128 :=
    Nat.mul_lt_mul_of_lt_of_lt (c := 2^64) (d := 2^64) a b
  exact ⟨by omega, safe _ _ (by omega) (by omega), safe _ _ (by omega) (by omega)⟩

def countPush (groups : Nat → List Nat) (key : Nat) : List Block → Block → List Block
  | [], next => [next]
  | last :: rest, next =>
    let l := last.flatMap groups
    let r := next.flatMap groups
    if l.count key * r.length < r.count key * l.length then next :: last :: rest
    else countPush groups key rest (last ++ next)

private theorem same_push (groups : Nat → List Nat) (key : Nat) (stack : List Block)
    (valid : ∀ xs ∈ stack, xs.flatMap groups ≠ []) (next : Block) (live : next.flatMap groups ≠ []) :
    countPush groups key stack next = push (sizes groups) (rates groups key) stack next := by
  induction stack generalizing next with
  | nil => rfl
  | cons last rest ih =>
    obtain ⟨prior, tail⟩ := List.forall_mem_cons.mp valid
    simp only [countPush, push, grouped_rate, count_order key _ _ prior live]
    split
    · rfl
    · exact ih tail _ (by simp [prior])

-- The count-only algorithm selects exactly the same boundaries as
-- the weighted least-squares fit on the tied groups, including repeats.
theorem count_stack (groups : Nat → List Nat) (key : Nat) (ids : Block)
    (live : ∀ i ∈ ids, groups i ≠ []) :
    (ids.foldl (fun stack i => countPush groups key stack [i]) []).reverse =
      solve (sizes groups) (rates groups key) ids := by
  have scan (xs : Block) (nonempty : ∀ i ∈ xs, groups i ≠ []) (stack : List Block)
      (inv : Invariant (sizes groups) (rates groups key) stack) :
      xs.foldl (fun st i => countPush groups key st [i]) stack =
        xs.foldl (fun st i => push (sizes groups) (rates groups key) st [i]) stack := by
    induction xs generalizing stack with
    | nil => rfl
    | cons i xs ih =>
      obtain ⟨first, tail⟩ := List.forall_mem_cons.mp nonempty
      have valid (b : Block) (hb : b ∈ stack) : b.flatMap groups ≠ [] := by
        have h := (inv.2 b hb).pos
        rw [(grouped_counts groups key b).1, Rat.natCast_pos, List.length_pos_iff] at h
        exact h
      have hi : 0 < sizes groups i := Rat.natCast_pos.mpr (List.length_pos_iff.mpr first)
      rw [List.foldl_cons, List.foldl_cons, same_push groups key stack valid [i] (by simpa)]
      exact ih tail _ (push_invariant inv (point i hi _))
  exact congrArg List.reverse (scan ids live [] (by simp [Invariant]))

-- At a fitted binary plateau even an exact half must select the lower
-- label. A strict majority is necessary and sufficient for the upper one.
theorem plateau_winner (xs : List Nat) (key : Nat) (live : xs ≠ []) :
    let p := rate key xs
    Normalization.first 2 (Normalization.binary p) =
      if xs.length < 2 * xs.count key then 1 else 0 := by
  obtain ⟨lo, hi, _⟩ := Normalization.block_rate key xs live
  have pos := Rat.natCast_pos.mpr (List.length_pos_iff.mpr live)
  have test : 1 < rate key xs + rate key xs ↔ xs.length < 2 * xs.count key := by
    rw [← Rat.natCast_lt_natCast, Nat.two_mul, Rat.natCast_add]
    have h : 1 < rate key xs + rate key xs ↔
        1 * (xs.length : Rat) < (rate key xs + rate key xs) * xs.length :=
      ⟨fun lt => Rat.mul_lt_mul_of_pos_right lt pos,
        fun lt => Rat.lt_of_mul_lt_mul_right lt (Rat.le_of_lt pos)⟩
    rw [h, Rat.one_mul, Rat.add_mul, times_rows]
  simp only [(Normalization.binary_row _ lo hi).2, test]

end IsotonicPool
