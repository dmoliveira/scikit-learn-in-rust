import RollingOrder

namespace HeapBoundary
open RollingOrder

-- The large-window index needs no total ordering *within* either half.
-- At an update, list the changed slot first in its half, and the opposite
-- heap root first in the other. The remaining slots may be in any order.
def Apart (lo hi : Keys) := ∀ a ∈ lo, ∀ b ∈ hi, a ≤ b
def Split (raw : Keys) (k : Nat) (s : Keys × Keys) :=
  s.1.length = k ∧ (s.1 ++ s.2).Perm raw ∧ Apart s.1 s.2

variable {raw lo hi rest : Keys} {k a b old : Nat}

theorem rearrange {l h : Keys} (ok : Split raw k (lo, hi)) (left : l.Perm lo)
    (right : h.Perm hi) : Split raw k (l, h) :=
  ⟨left.length_eq.trans ok.1, (left.append right).trans ok.2.1,
   fun _ ha _ hb => ok.2.2 _ (left.subset ha) _ (right.subset hb)⟩

theorem sorted_root (ok : Split raw k (a :: lo, hi)) (top : ∀ y ∈ lo, y ≤ a) :
    (sorted raw)[k - 1]? = some a := by
  have cut := ok.2.2
  have left (y) (hy : y ∈ sorted lo) := top y (List.mem_mergeSort.mp hy)
  have right (z) (hz : z ∈ sorted hi) := cut a List.mem_cons_self z (List.mem_mergeSort.mp hz)
  have order : (sorted lo ++ a :: sorted hi).Pairwise (· ≤ ·) := by
    refine List.pairwise_append.mpr ⟨ordered _, List.pairwise_cons.mpr ⟨right, ordered _⟩, ?_⟩
    intro y hy z hz
    rcases List.mem_cons.mp hz with rfl | mem
    · exact left y hy
    · exact Nat.le_trans (left y hy) (right z mem)
  have perm : Split raw k (a :: sorted lo, sorted hi) :=
    rearrange ok (List.Perm.cons a (List.mergeSort_perm _ _)) (List.mergeSort_perm _ _)
  have same := sort_eq order (List.perm_middle.trans perm.2.1)
  have size : lo.length + 1 = k := ok.1
  have index : k - 1 = (sorted lo).length := by rw [← size]; simp [sorted]
  rw [← same, index, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
  rfl

-- Only a strict crossing needs a swap. On equality both keys stay put.
def exchange (a b : Nat) (lo hi : Keys) :=
  if b < a then (b :: lo, a :: hi) else (a :: lo, b :: hi)

theorem crossing (apart : Apart lo hi)
    (left : ∀ y ∈ lo, y ≤ max a b) (right : ∀ z ∈ hi, min a b ≤ z) :
    Split (a :: b :: (lo ++ hi)) (lo.length + 1) (exchange a b lo hi) := by
  unfold exchange
  split
  · refine ⟨rfl, (List.Perm.cons b List.perm_middle).trans (List.Perm.swap _ _ _), ?_⟩
    intro y hy z hz
    rcases List.mem_cons.mp hy with rfl | yl <;> rcases List.mem_cons.mp hz with rfl | zh
    · omega
    · have := right z zh; omega
    · have := left y yl; omega
    · exact apart _ yl _ zh
  · refine ⟨rfl, List.Perm.cons a List.perm_middle, ?_⟩
    intro y hy z hz
    rcases List.mem_cons.mp hy with rfl | yl <;> rcases List.mem_cons.mp hz with rfl | zh
    · omega
    · have := right z zh; omega
    · have := left y yl; omega
    · exact apart _ yl _ zh

private theorem transfer {s : Keys × Keys} (ok : Split raw k s) (same : raw.Perm rest) :
    Split rest k s := ⟨ok.1, ok.2.1.trans same, ok.2.2⟩

def changeLow (x : Nat) (lo : Keys) : Keys → Keys × Keys
  | [] => (x :: lo, [])
  | b :: hi => exchange x b lo hi

def changeHigh (x : Nat) (lo hi : Keys) : Keys × Keys :=
  match lo with
  | [] => ([], x :: hi)
  | a :: tail => exchange a x tail hi

-- Before the window fills, a slot enters the lower half until it has k
-- elements. The same insertions also apply after removing a known slot.
theorem insert_low (ok : Split raw k (lo, hi)) (root : ∀ b t, hi = b :: t → ∀ z ∈ t, b ≤ z)
    (x : Nat) : Split (raw ++ [x]) (k + 1) (changeLow x lo hi) := by
  have size : lo.length = k := ok.1
  have same := (List.Perm.cons x ok.2.1).trans (List.perm_append_comm (l₁ := [x]))
  cases hi with
  | nil => exact ⟨congrArg Nat.succ size, same, by simp [changeLow, Apart]⟩
  | cons b hi =>
    rw [← size]
    have apart : Apart lo hi := fun y hy z hz => ok.2.2 y hy z (List.mem_cons_of_mem _ hz)
    apply transfer (crossing apart (a := x) (b := b) ?_ ?_)
    · exact (List.Perm.cons x List.perm_middle.symm).trans same
    · exact fun y hy => Nat.le_trans (ok.2.2 y hy b List.mem_cons_self) (Nat.le_max_right _ _)
    · exact fun z hz => Nat.le_trans (Nat.min_le_right _ _) (root b hi rfl z hz)

theorem insert_high (ok : Split raw k (a :: lo, hi)) (root : ∀ y ∈ lo, y ≤ a) (x : Nat) :
    Split (raw ++ [x]) k (changeHigh x (a :: lo) hi) := by
  have size : lo.length + 1 = k := ok.1
  have apart : Apart lo hi := fun y hy z hz => ok.2.2 y (List.mem_cons_of_mem _ hy) z hz
  rw [← size]
  apply transfer (crossing apart (a := a) (b := x) ?_ ?_)
  · exact ((List.Perm.swap x a _).trans (List.Perm.cons x ok.2.1)).trans
      (List.perm_append_comm (l₁ := [x]))
  · exact fun y hy => Nat.le_trans (root y hy) (Nat.le_max_left _ _)
  · exact fun z hz => Nat.le_trans (Nat.min_le_left _ _) (ok.2.2 a List.mem_cons_self z hz)

theorem replace_low (ok : Split (old :: rest) k (old :: lo, hi))
    (root : ∀ b t, hi = b :: t → ∀ z ∈ t, b ≤ z) (x : Nat) :
    Split (rest ++ [x]) k (changeLow x lo hi) := by
  have size : lo.length + 1 = k := ok.1
  rw [← size]
  exact insert_low ⟨rfl, ok.2.1.cons_inv,
    fun y hy => ok.2.2 y (List.mem_cons_of_mem _ hy)⟩ root x

theorem replace_high (ok : Split (old :: rest) k (a :: lo, old :: hi))
    (root : ∀ y ∈ lo, y ≤ a) (x : Nat) : Split (rest ++ [x]) k (changeHigh x (a :: lo) hi) := by
  have keep : ((a :: lo) ++ hi).Perm rest := (List.perm_middle.symm.trans ok.2.1).cons_inv
  have prior : Split rest k (a :: lo, hi) :=
    ⟨ok.1, keep, fun y hy z hz => ok.2.2 y hy z (List.mem_cons_of_mem _ hz)⟩
  exact insert_high prior root x

-- Heap order needs checking only on parent edges. This argument works
-- for the maximum on the left and the minimum on the right.
def Edges (first : Nat → Nat → Prop) (xs : Keys) :=
  ∀ (i : Nat) (inside : i < xs.length), 0 < i →
    first (xs[(i - 1) / 2]'(by omega)) xs[i]

theorem root_order {first : Nat → Nat → Prop} (refl : ∀ i, first i i)
    (trans : ∀ i j k, first i j → first j k → first i k)
    (edges : Edges first (a :: lo)) : ∀ y ∈ lo, first a y := by
  have all (i : Nat) (hi : i < (a :: lo).length) : first a (a :: lo)[i] := by
    induction i using Nat.strongRecOn with
    | ind i ih =>
      by_cases zero : i = 0
      · subst i; exact refl _
      · exact trans _ _ _ (ih ((i-1)/2) (by omega) (by omega)) (edges i hi (by omega))
  intro y hy
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp (List.mem_cons_of_mem a hy)
  exact all i hi

theorem repaired_rank {l h : Keys} (ok : Split raw k (lo, hi)) (left : (a :: l).Perm lo)
    (right : h.Perm hi) (edges : Edges (· ≥ ·) (a :: l)) :
    (sorted raw)[k - 1]? = some a :=
  sorted_root (rearrange ok left right)
    (root_order (first := (· ≥ ·)) Nat.le_refl (fun _ _ _ p q => Nat.le_trans q p) edges)

-- Global offsets used for both the slot and its inverse position fit
-- in u16 even when the two heaps together use all 65,536 slots.
theorem heap_offsets {base size i : Nat} (fits : base + size ≤ 65536) (inside : i < size) :
    base + i ≤ 65535 ∧
    (0 < i → (i - 1) / 2 < i ∧ base + (i - 1) / 2 ≤ 65535) ∧
    (i < size / 2 ↔ 2 * i + 1 < size) ∧
    (i < size / 2 → i < 2 * i + 1 ∧ base + (2 * i + 1) ≤ 65535) ∧
    (2 * i + 2 < size → base + (2 * i + 2) ≤ 65535) := by omega

-- Slot and position arrays, restricted to the allocated range. During
-- repair the held slot logically occupies the hole. Crossing the boundary
-- leaves two inverse writes pending until the two repairs finish.
abbrev Map := Nat → Nat
def put (xs : Map) (i v : Nat) := fun j => if j = i then v else xs j
def swap (i j k : Nat) := if k = i then j else if k = j then i else k
def Inverse (n : Nat) (slots positions : Map) (pending : Nat → Prop) :=
  (∀ i < n, ∀ j < n, slots i = slots j → i = j) ∧
  (∀ i < n, ¬pending i → positions (slots i) = i)

variable {n i j : Nat} {slots positions : Map} {pending : Nat → Prop}

theorem initial_maps (n : Nat) : Inverse n id id (fun _ => False) :=
  ⟨fun _ _ _ _ eq => eq, fun _ _ _ => rfl⟩

theorem swap_positions (hi : i < n) (hj : j < n) (k : Nat) (hk : k < n) :
    swap i j k < n ∧ swap i j (swap i j k) = k := by
  unfold swap
  grind

private theorem unique_swap (ok : Inverse n slots positions pending) (hi : i < n) (hj : j < n) :
    ∀ p < n, ∀ q < n, slots (swap i j p) = slots (swap i j q) → p = q := by
  intro p hp q hq eq
  have ep := swap_positions hi hj p hp
  have eq' := swap_positions hi hj q hq
  exact ep.2.symm.trans ((congrArg (swap i j) (ok.1 _ ep.1 _ eq'.1 eq)).trans eq'.2)

theorem crossed_maps (ok : Inverse n slots positions (fun _ => False)) (hi : i < n) (hj : j < n) :
    Inverse n (slots ∘ swap i j) positions (fun k => k = i ∨ k = j) := by
  refine ⟨unique_swap ok hi hj, ?_⟩
  intro k hk other
  obtain ⟨a, b⟩ := not_or.mp other
  simpa [swap, a, b] using ok.2 k hk (by simp)

-- One copy from a chosen parent or child is logically a transposition:
-- the new physical hole is filled only on the final write.
theorem move_hole (xs : Map) (held : Nat) (different : i ≠ j) :
    put (put xs i (xs j)) j held = put xs i held ∘ swap i j := by
  funext k
  simp only [put, Function.comp_apply, swap]
  grind

theorem displaced_slot (ok : Inverse n slots positions (fun k => k = i ∨ pending k))
    (hi : i < n) (hj : j < n) :
    Inverse n (slots ∘ swap i j) (put positions (slots j) i) (fun k => k = j ∨ pending k) := by
  refine ⟨unique_swap ok hi hj, ?_⟩
  intro k hk free
  obtain ⟨ne, done⟩ := not_or.mp free
  by_cases eq : k = i
  · simp [Function.comp_apply, put, swap, eq]
  · have other : slots k ≠ slots j := fun same => ne (ok.1 _ hk _ hj same)
    simpa [Function.comp_apply, put, swap, eq, ne, other] using ok.2 k hk (by simp [eq, done])

theorem finish_hole (ok : Inverse n slots positions (fun k => k = i ∨ pending k))
    (hi : i < n) : Inverse n slots (put positions (slots i) i) pending := by
  refine ⟨ok.1, ?_⟩
  intro k hk done
  by_cases eq : k = i
  · simp [put, eq]
  · have other : slots k ≠ slots i := fun same => eq (ok.1 _ hk _ hi same)
    simpa [put, other] using ok.2 k hk (by simp [eq, done])

-- Any in-range location holding the expiring slot is found directly,
-- including a slot moved across the boundary at the previous update.
theorem locate (ok : Inverse n slots positions (fun _ => False)) (hi : i < n) :
    positions (slots i) = i ∧ slots (positions (slots i)) = slots i := by
  rw [ok.2 i hi (by simp)]
  exact ⟨rfl, rfl⟩

end HeapBoundary
