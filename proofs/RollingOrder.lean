import LabelIdentity

namespace RollingOrder
open ClassColumns LabelIdentity

-- Keys preserve total_cmp on the admitted finite errors. In particular,
-- negative and positive zero have distinct keys; repeated keys are allowed.
abbrev Keys := List Nat
def sorted (xs : Keys) := xs.mergeSort fun a b => decide (a ≤ b)

theorem ordered (xs : Keys) : (sorted xs).Pairwise (· ≤ ·) := by
  simpa [sorted] using List.pairwise_mergeSort (le := fun a b : Nat => decide (a ≤ b))
    (by simp; omega) (by simp; omega) xs

theorem sort_eq {xs ys : Keys} (order : xs.Pairwise (· ≤ ·)) (same : xs.Perm ys) :
    xs = sorted ys :=
  List.Perm.eq_of_pairwise (fun _ _ _ _ => Nat.le_antisymm) order (ordered ys)
    (same.trans (List.mergeSort_perm _ _).symm)

variable {xs : Keys} {old x : Nat}

theorem insertion_point (order : xs.Pairwise (· ≤ ·)) (x : Nat) :
    lower xs x 0 xs.length = slot xs x ∧ slot xs x ≤ xs.length := by
  have bound : slot xs x ≤ xs.length := (List.takeWhile_prefix _).length_le
  exact ⟨search_window order x _ _ (Nat.zero_le _) bound (Nat.le_refl _), bound⟩

-- An outgoing key always occurs. When several match, removing the first
-- one is sufficient even if the outgoing ring slot belonged to another.
theorem first_copy (order : xs.Pairwise (· ≤ ·)) (hit : old ∈ xs) :
    xs[slot xs old]? = some old := by
  induction xs with
  | nil => simp at hit
  | cons a xs ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.mp order
    rcases List.mem_cons.mp hit with rfl | inside
    · simp [slot]
    · have := first _ inside
      by_cases lt : a < old
      · simpa [slot, List.takeWhile_cons, lt] using ih rest inside
      · have : a = old := by omega
        simp [slot, this]

theorem remove_copy (order : xs.Pairwise (· ≤ ·)) (hit : old ∈ xs) :
    xs.Perm (old :: xs.eraseIdx (slot xs old)) := by
  obtain ⟨inside, eq⟩ := List.getElem?_eq_some_iff.mp (first_copy order hit)
  have split := List.take_append_drop (slot xs old) xs
  rw [List.drop_eq_getElem_cons inside, eq] at split
  rw [List.eraseIdx_eq_take_drop_succ]
  calc
    xs = xs.take (slot xs old) ++ old :: xs.drop (slot xs old + 1) := split.symm
    List.Perm _ _ := List.perm_middle

-- Each half may lose a key but cannot gain one before the final write.
theorem place (order : xs.Pairwise (· ≤ ·)) {a b : Keys}
    (left : a.Sublist (xs.take (slot xs x))) (right : b.Sublist (xs.drop (slot xs x))) :
    (a ++ x :: b).Pairwise (· ≤ ·) := by
  have lt (y) (hy : y ∈ a) : y < x := by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp (left.subset hy)
    rw [List.getElem_take]
    simp only [List.length_take] at hi
    exact (before_slot order x i (by omega)).mp (by omega)
  have ge (y) (hy : y ∈ b) : x ≤ y := by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp (right.subset hy)
    rw [List.getElem_drop]
    simp only [List.length_drop] at hi
    exact Nat.le_of_not_gt (fun h => by
      have := (before_slot order x (slot xs x + i) (by omega)).mpr h
      omega)
  refine List.pairwise_append.mpr ⟨order.take.sublist left,
    List.pairwise_cons.mpr ⟨ge, order.drop.sublist right⟩, ?_⟩
  intro y hy z hz
  have low := Nat.le_of_lt (lt y hy)
  rcases List.mem_cons.mp hz with rfl | mem
  · exact low
  · exact Nat.le_trans low (ge z mem)

def insert (xs : Keys) (x : Nat) :=
  xs.take (slot xs x) ++ x :: xs.drop (slot xs x)

theorem growing_index (raw : Keys) (x : Nat) :
    insert (sorted raw) x = sorted (raw ++ [x]) := by
  apply sort_eq (place (ordered raw) (.refl _) (.refl _))
  apply List.Perm.trans List.perm_middle
  rw [List.take_append_drop]
  exact (List.Perm.cons x (List.mergeSort_perm _ _)).trans
    (List.perm_append_comm (l₁ := [x]))

-- Both offsets refer to the old array. The two branches describe exactly
-- the untouched prefix, the shifted interval, the write and the suffix.
def shift (xs : Keys) (remove ins x : Nat) :=
  if remove < ins then
    xs.take remove ++ (xs.drop (remove + 1)).take (ins - (remove + 1)) ++ x :: xs.drop ins
  else
    xs.take ins ++ x :: ((xs.drop ins).take (remove - ins) ++ xs.drop (remove + 1))

theorem shift_slices {remove ins : Nat} (xs : Keys) (x : Nat) :
    shift xs remove ins x =
      if remove < ins then (xs.take ins).eraseIdx remove ++ x :: xs.drop ins
      else xs.take ins ++ x :: (xs.drop ins).eraseIdx (remove - ins) := by
  unfold shift
  split
  · rw [List.eraseIdx_eq_take_drop_succ, List.take_take, List.drop_take,
      Nat.min_eq_left (by omega)]
  · rw [List.eraseIdx_eq_take_drop_succ, List.drop_drop,
      show ins + (remove - ins + 1) = remove + 1 by omega]

theorem shift_bounds {remove ins n : Nat} (outgoing : remove < n) (incoming : ins ≤ n) :
    (if remove < ins then remove + 1 ≤ ins ∧ remove + (ins - (remove + 1)) = ins - 1 ∧
        ins - 1 < n
     else ins ≤ remove ∧ ins + 1 + (remove - ins) = remove + 1 ∧ remove + 1 ≤ n) := by
  split <;> omega

theorem shift_perm {remove ins : Nat} (inside : ins ≤ xs.length) (x : Nat) :
    (shift xs remove ins x).Perm (x :: xs.eraseIdx remove) := by
  have side := List.eraseIdx_append (l := xs.take ins) (l' := xs.drop ins) (k := remove)
  rw [List.take_append_drop, List.length_take, Nat.min_eq_left inside] at side
  rw [shift_slices, side]
  split <;> exact List.perm_middle

theorem shift_order (order : xs.Pairwise (· ≤ ·)) (remove x : Nat) :
    (shift xs remove (slot xs x) x).Pairwise (· ≤ ·) := by
  rw [shift_slices]
  split
  · exact place order (List.eraseIdx_sublist _ _) (.refl _)
  · exact place order (.refl _) (List.eraseIdx_sublist _ _)

theorem full_index (old x : Nat) (rest : Keys) :
    let xs := sorted (old :: rest)
    shift xs (slot xs old) (slot xs x) x = sorted (rest ++ [x]) := by
  let ys := sorted (old :: rest)
  have live : ys.Perm (old :: rest) := List.mergeSort_perm _ _
  have order := ordered (old :: rest)
  have expired := remove_copy order (live.symm.subset List.mem_cons_self)
  have keep := (expired.symm.trans live).cons_inv
  apply sort_eq (shift_order order _ _)
  exact (shift_perm (insertion_point order x).2 x).trans
    ((List.Perm.cons x keep).trans (List.perm_append_comm (l₁ := [x])))

-- In physical order the newer part precedes the oldest slot. Writing it
-- and advancing the cursor also works at the last slot (cursor wraps).
def chronological (slots : Keys) (cursor : Nat) := slots.drop cursor ++ slots.take cursor

theorem ring_read (newer older : Keys) :
    chronological (newer ++ older) newer.length = older ++ newer := by
  rw [chronological, List.take_left, List.drop_left]

theorem ring_write (newer older : Keys) (old x : Nat) :
    let slots := newer ++ old :: older
    let next := if newer.length + 1 = slots.length then 0 else newer.length + 1
    chronological (slots.set newer.length x) next = older ++ newer ++ [x] := by
  cases older with
  | nil => simp [chronological, List.set_append_right]
  | cons a rest =>
    have next : newer.length + 1 ≠ (newer ++ old :: a :: rest).length := by simp
    have write : (newer ++ old :: a :: rest).set newer.length x = (newer ++ [x]) ++ a :: rest := by
      simp [List.set_append_right]
    simp only [ite_eq_right next, write]
    rw [show newer.length + 1 = (newer ++ [x]).length by simp, ring_read, List.append_assoc]

def recent (w : Nat) (xs : Keys) := xs.drop (xs.length - w)
def restored (w : Nat) (xs : Keys) := (recent w xs, sorted (recent w xs))

def push (w : Nat) (state : Keys × Keys) (x : Nat) : Keys × Keys :=
  let (raw, index) := state
  if raw.length < w then (raw ++ [x], insert index x)
  else match raw with
    | [] => ([], [])
    | old :: tail => (tail ++ [x], shift index (slot index old) (slot index x) x)

theorem recent_length (w : Nat) (xs : Keys) : (recent w xs).length = min xs.length w := by
  simp only [recent, List.length_drop]
  omega

theorem recent_append (w : Nat) (past more : Keys) :
    recent w (recent w past ++ more) = recent w (past ++ more) := by
  have le : past.length - w ≤ past.length := by omega
  unfold recent
  simp only [List.length_append, List.length_drop]
  rw [← List.drop_append_of_le_length le, List.drop_drop]
  congr 1
  omega

theorem push_rebuild {w : Nat} (positive : 0 < w) (past : Keys) (x : Nat) :
    push w (restored w past) x = restored w (past ++ [x]) := by
  have size := recent_length w past
  unfold restored
  rw [← recent_append w past [x]]
  cases eq : recent w past with
  | nil => simp [push, positive, recent, Nat.sub_eq_zero_of_le positive, growing_index]
  | cons old rest =>
    rw [eq, List.length_cons] at size
    by_cases lt : (old :: rest).length < w
    · have keep : recent w ((old :: rest) ++ [x]) = (old :: rest) ++ [x] := by
        unfold recent
        rw [Nat.sub_eq_zero_of_le (by simp only [List.length_append, List.length_singleton]; omega),
          List.drop_zero]
      simp only [push, ite_eq_left lt, growing_index, keep]
    · have trim : recent w ((old :: rest) ++ [x]) = rest ++ [x] := by
        unfold recent
        rw [show ((old :: rest) ++ [x]).length - w = 1 by
          simp only [List.length_cons, List.length_append, List.length_nil] at lt ⊢
          omega]
        rfl
      simp only [push, ite_eq_right lt, full_index, trim]

theorem replay {w : Nat} (positive : 0 < w) (past more : Keys) :
    more.foldl (push w) (restored w past) = restored w (past ++ more) := by
  induction more generalizing past with
  | nil => simp
  | cons x more ih =>
    rw [List.foldl_cons, push_rebuild positive, ih, List.append_assoc]
    rfl

def value (w rank : Nat) (state : Keys × Keys) : Option Nat :=
  if state.1.length = w then state.2[rank - 1]? else none

theorem rolling_rank {w rank : Nat} (pos : 0 < rank) (valid : rank ≤ w) (past more : Keys) :
    value w rank (more.foldl (push w) (restored w past)) =
      if w ≤ (past ++ more).length then (sorted (recent w (past ++ more)))[rank - 1]? else none := by
  rw [replay (by omega), value, restored]
  rw [recent_length]
  split <;> split <;> first | rfl | omega

theorem rank_available {w rank : Nat} (pos : 0 < rank) (valid : rank ≤ w) (past : Keys) :
    (value w rank (restored w past)).isSome = true ↔ w ≤ past.length := by
  simp only [value, restored, recent_length, sorted]
  split <;> simp [List.length_mergeSort, recent_length] <;> omega

-- The order of two distinct but numerically equal zeros can be invisible
-- in the present minimum and visible on the very next receipt.
theorem expiration_witness :
    value 2 1 (restored 2 [0, 1]) = value 2 1 (restored 2 [1, 0]) ∧
    value 2 1 (push 2 (restored 2 [0, 1]) 2) ≠
      value 2 1 (push 2 (restored 2 [1, 0]) 2) := by
  have pair {a b : Nat} (le : a ≤ b) : sorted [a, b] = [a, b] :=
    (sort_eq (by simp [le]) (.refl _)).symm
  have swap : sorted [1, 0] = [0, 1] := (sort_eq (by decide) (List.Perm.swap _ _ _)).symm
  rw [push_rebuild (by decide), push_rebuild (by decide)]
  simp [value, restored, recent, swap, pair (show 0 ≤ 1 by decide),
    pair (show 1 ≤ 2 by decide), pair (show 0 ≤ 2 by decide)]

end RollingOrder
