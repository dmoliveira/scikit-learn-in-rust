import Std

namespace BitMasks

-- Both histogram prediction (64 rows) and univariate selection (32
-- columns) visit the low bit, then clear it with word &= word - 1.
variable {w : Nat}

def positions (x : BitVec w) := (List.range w).filter x.getLsbD

def clear (x : BitVec w) := x &&& (x - 1#w)

-- Subtracting one borrows through precisely the zero bits below k.
private theorem borrow (n k : Nat) (on : n.testBit k = true)
    (below : ∀ j < k, n.testBit j = false) (i : Nat) :
    (n.testBit i && (n - 1).testBit i) = (n.testBit i && decide (k < i)) := by
  induction k generalizing n i with
  | zero =>
    rw [Nat.mod_two_eq_one_iff_testBit_zero.symm] at on
    cases i with
    | zero => simp [Nat.testBit_zero, show (n - 1) % 2 ≠ 1 by omega]
    | succ i =>
      rw [Nat.testBit_add_one, Nat.testBit_add_one, show (n - 1) / 2 = n / 2 by omega]
      simp
  | succ k ih =>
    have lo := below 0 (by omega)
    cases i with
    | zero => simp [lo]
    | succ i =>
      simp only [Nat.testBit_zero, decide_eq_false_iff_not] at lo
      rw [Nat.testBit_add_one] at on
      rw [Nat.testBit_add_one, Nat.testBit_add_one, show (n - 1) / 2 = n / 2 - 1 by omega]
      simpa using ih (n / 2) on (fun j hj => by
        rw [← Nat.testBit_add_one]; exact below (j+1) (by omega)) i

private theorem ctz_inside (x : BitVec w) (live : x ≠ 0#w) : x.ctz.toNat < w := by
  apply Nat.lt_of_not_ge
  intro h
  have on := BitVec.getLsbD_true_ctz_of_ne_zero live
  rw [BitVec.getLsbD_of_ge _ _ h] at on
  contradiction

theorem clear_lowest (x : BitVec w) (live : x ≠ 0#w) (i : Nat) :
    (clear x).getLsbD i = (x.getLsbD i && decide (x.ctz.toNat < i)) := by
  have on := BitVec.getLsbD_true_ctz_of_ne_zero live
  have inside := ctz_inside x live
  have one : 1#w ≤ x := by
    rw [BitVec.le_def, BitVec.toNat_one (by omega)]
    have ne : x.toNat ≠ (0#w).toNat := fun h => live (BitVec.toNat_inj.mp h)
    rw [BitVec.toNat_zero] at ne
    omega
  rw [clear, BitVec.getLsbD_and, ← BitVec.testBit_toNat, ← BitVec.testBit_toNat,
    BitVec.toNat_sub_of_le one, BitVec.toNat_one (by omega)]
  exact borrow _ _ (by rwa [BitVec.testBit_toNat]) (fun j hj => by
    rw [BitVec.testBit_toNat]; exact BitVec.getLsbD_false_of_lt_ctz hj) i

private theorem ordered (x : BitVec w) : (positions x).Pairwise (· < ·) :=
  List.pairwise_lt_range.filter _

private theorem increasing_ext {a b : List Nat} (ha : a.Pairwise (· < ·))
    (hb : b.Pairwise (· < ·)) (same : ∀ i, i ∈ a ↔ i ∈ b) : a = b := by
  have perm := (List.perm_ext_iff_of_nodup (ha.imp Nat.ne_of_lt) (hb.imp Nat.ne_of_lt)).mpr same
  exact perm.eq_of_pairwise (by intros; omega) ha hb

private theorem peel (x : BitVec w) (live : x ≠ 0#w) :
    positions x = x.ctz.toNat :: positions (clear x) := by
  have on := BitVec.getLsbD_true_ctz_of_ne_zero live
  have inside := ctz_inside x live
  have first : ∀ i ∈ positions (clear x), x.ctz.toNat < i := by
    simp [positions, clear_lowest x live]
  apply increasing_ext (ordered x) (List.pairwise_cons.mpr ⟨first, ordered _⟩)
  intro i
  simp only [positions, List.mem_filter, List.mem_range, List.mem_cons, clear_lowest x live,
    Bool.and_eq_true, decide_eq_true_eq]
  rcases Nat.lt_trichotomy i x.ctz.toNat with h | h | h
  · simp [BitVec.getLsbD_false_of_lt_ctz h, Nat.ne_of_lt h]
  · simp [h, on, inside]
  · simp [h, Nat.ne_of_gt h]

-- A tie quota can end the loop early. A budget of w suffices even for
-- a full word. The test for zero always precedes ctz and subtraction.
def drain : Nat → BitVec w → List Nat
  | 0, _ => []
  | n+1, x => if x = 0#w then [] else x.ctz.toNat :: drain n (clear x)

theorem drain_prefix (x : BitVec w) (n : Nat) :
    drain n x = (positions x).take n := by
  induction n generalizing x with
  | zero => simp [drain]
  | succ n ih =>
    by_cases live : x = 0#w
    · simp [drain, live, positions]
    · rw [drain, ite_eq_right live, peel x live, List.take_succ_cons, ih]

theorem drain_word (x : BitVec w) :
    drain w x = (List.range w).filter x.getLsbD := by
  rw [drain_prefix, List.take_of_length_le]
  · rfl
  simpa [positions] using List.length_filter_le x.getLsbD (List.range w)

-- A short tail is still reversed in the full 32-bit word. Reversing
-- the index back maps exactly onto the original positions, last first.
theorem reverse_prefix (x : BitVec w) (n : Nat) :
    (drain n x.reverse).map (fun i => w - 1 - i) = (positions x).reverse.take n := by
  rw [drain_prefix, List.map_take]
  congr 1
  have down : ((positions x.reverse).map (fun i => w - 1 - i)).Pairwise (· > ·) := by
    apply List.pairwise_map.mpr
    apply (ordered _).imp_of_mem
    simp only [positions, List.mem_filter, List.mem_range]
    intros
    omega
  apply List.reverse_eq_iff.mp
  apply increasing_ext (List.pairwise_reverse.mpr down) (ordered x)
  intro i
  simp only [List.mem_reverse, List.mem_map, positions, List.mem_filter, List.mem_range,
    BitVec.getLsbD_reverse, BitVec.getMsbD_eq_getLsbD, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨j, ⟨hj, _, h⟩, rfl⟩
    exact ⟨by omega, h⟩
  · rintro ⟨hi, h⟩
    exact ⟨w - 1 - i, by simp [show w - 1 - (w - 1 - i) = i by omega, h]; omega⟩

def mark (x : BitVec w) (i : Nat) := x ||| (1#w <<< i)

private theorem marked (xs : List Nat) (x : BitVec w) (i : Nat) (inside : i < w) :
    (xs.foldl mark x).getLsbD i = true ↔ x.getLsbD i = true ∨ i ∈ xs := by
  induction xs generalizing x with
  | nil => simp
  | cons j xs ih =>
    rw [List.foldl_cons, ih]
    simp only [mark, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_one,
      Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq,
      decide_eq_false_iff_not, List.mem_cons]
    rw [show ((i < w ∧ ¬i < j) ∧ 0 < w ∧ i - j = 0) ↔ i = j by omega, or_assoc]

-- The inner tie loop ORs each chosen bit into the strict winners before
-- draining them together. Output order need not follow insertion order.
theorem ranked_block (above equal : BitVec w) (ties : Nat) :
    let keep := (drain ties equal).foldl mark above
    drain w keep = (List.range w).filter (fun i =>
      above.getLsbD i || decide (i ∈ (positions equal).take ties)) := by
  intro keep
  rw [drain_word]
  apply List.filter_congr
  intro i hi
  apply Bool.eq_iff_iff.mpr
  rw [marked _ _ _ (List.mem_range.mp hi), drain_prefix]
  simp

-- Equal-score masks paired with their original column offsets.
abbrev Block (w : Nat) := Nat × BitVec w

def indices (b : Block w) := (positions b.2).map (b.1 + ·)

def spend (late : Bool) : List (Block w) → Nat → List Nat
  | [], _ => []
  | b :: bs, n =>
    let localIds := if late then (drain n b.2.reverse).map (fun i => w - 1 - i)
                    else drain n b.2
    localIds.map (b.1 + ·) ++ spend late bs (n - localIds.length)

private theorem spend_order (late : Bool) (bs : List (Block w)) (n : Nat) :
    spend late bs n =
      (bs.flatMap (fun b => if late then (indices b).reverse else indices b)).take n := by
  induction bs generalizing n with
  | nil => simp [spend]
  | cons b bs ih =>
    rw [spend, List.flatMap_cons, List.take_append]
    simp only [reverse_prefix]
    cases late <;> simp only [Bool.false_eq_true, ↓reduceIte, drain_prefix,
      ih, List.map_take, indices, List.map_reverse, List.length_take, List.length_reverse,
      List.length_map]
    all_goals rw [show n - min n (positions b.2).length = n - (positions b.2).length by omega]

theorem tie_budget (bs : List (Block w)) (n : Nat) :
    spend false bs n = (bs.flatMap indices).take n ∧
    spend true bs.reverse n = (bs.flatMap indices).reverse.take n := by
  rw [spend_order, spend_order, List.reverse_flatMap]
  simp [Function.comp_def]

end BitMasks
