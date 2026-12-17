import HeapRepair

namespace HeapWrites

open HeapBoundary HeapRepair

-- The slot and inverse maps use global addresses. Only the hole and
-- the offsets of the parent and children are local to one heap.
structure Tables where
  slots : Map
  pos : Map

structure Saved extends Tables where
  i : Nat
  held : Nat

def region (base : Nat) (xs : Map) : Map := fun i => xs (base+i)
def start (base i : Nat) (a : Tables) : Saved := ⟨a, i, a.slots (base+i)⟩
def copy (base : Nat) (d : Saved) (j : Nat) : Saved :=
  let x := d.slots (base+j)
  ⟨⟨put d.slots (base+d.i) x, put d.pos x (base+d.i)⟩, j, d.held⟩

-- `whole` is a logical view. In the loop the physical array has a
-- duplicate of the last displaced slot, not the held slot, at base+i.
def whole (base : Nat) (d : Saved) := put d.slots (base+d.i) d.held
def localView (base : Nat) (d : Saved) : Cursor := ⟨region base (whole base d), d.i⟩
def finish (base : Nat) (d : Saved) : Tables :=
  ⟨whole base d, put d.pos d.held (base+d.i)⟩

variable {a : Tables} {d : Saved} {base size width i j : Nat}
  {pending : Nat → Prop} {r : Priority}

theorem opening (base i : Nat) (a : Tables) : whole base (start base i a) = a.slots := by
  funext k
  by_cases h : k = base+i <;> simp [start, whole, put, h]

theorem read_slot (base : Nat) (d : Saved) (j : Nat) :
    (localView base d).slots j = if j = d.i then d.held else d.slots (base+j) := by
  simp [localView, region, whole, put]

theorem copy_view (diff : d.i ≠ j) :
    localView base (copy base d j) = slide (localView base d) j := by
  have ne : base+d.i ≠ base+j := by omega
  have eq : whole base (copy base d j) = whole base d ∘ swap (base+d.i) (base+j) :=
    move_hole _ _ ne
  unfold localView slide
  rw [eq]
  congr 1
  funext k
  simp only [region, Function.comp_apply, swap, Nat.add_left_cancel_iff]
  by_cases h : k = d.i
  · simp [h]
  by_cases e : k = j <;> simp [h, e, Ne.symm diff]

-- An outstanding write in the other half may remain throughout this
-- repair. The frame includes inactive positions beyond both heaps.
structure Safe (width base size : Nat) (before : Map) (pending : Nat → Prop)
    (d : Saved) : Prop where
  fits : base + size ≤ width
  inside : d.i < size
  bounded (k : Nat) : k < width → whole base d k < width
  frame (k : Nat) : k < base ∨ base+size ≤ k → whole base d k = before k
  inverse : Inverse width (whole base d) d.pos (fun k => k = base+d.i ∨ pending k)

variable {before : Map}

theorem copy_safe (ok : Safe width base size before pending d)
    (dst : j < size) (diff : d.i ≠ j) : Safe width base size before pending (copy base d j) := by
  have fits := ok.fits
  have inside := ok.inside
  have hi : base+d.i < width := by omega
  have hj : base+j < width := by omega
  have ne : base+d.i ≠ base+j := by omega
  have eq : whole base (copy base d j) = whole base d ∘ swap (base+d.i) (base+j) :=
    move_hole _ _ ne
  refine ⟨fits, dst, ?_, ?_, ?_⟩
  · intro k hk
    rw [eq]
    exact ok.bounded _ (swap_positions hi hj _ hk).1
  · intro k hk
    have fixed : swap (base+d.i) (base+j) k = k := by
      simp [swap, show k ≠ base+d.i by omega, show k ≠ base+j by omega]
    rw [eq, Function.comp_apply, fixed]
    exact ok.frame k hk
  · have same : whole base d (base+j) = d.slots (base+j) := by simp [whole, put, Ne.symm diff]
    have updated := displaced_slot ok.inverse hi hj
    rw [same, ← eq] at updated
    exact updated

theorem close_safe (ok : Safe width base size before pending d) :
    Inverse width (finish base d).slots (finish base d).pos pending := by
  have hi := Nat.lt_of_lt_of_le (Nat.add_lt_add_left ok.inside base) ok.fits
  have done := finish_hole ok.inverse hi
  have same : whole base d (base+d.i) = d.held := by simp [whole, put]
  rw [same] at done
  exact done

-- Evaluate the comparisons in the local view, then make only the
-- physical copy and inverse write. `read_slot` identifies each read:
-- the hole supplies the saved ID; every other offset reads the array.
def up (base : Nat) (r : Priority) : Nat → Saved → Saved
  | 0, d => d
  | k+1, d =>
    let s := localView base d
    if 0 < s.i ∧ ¬r.first (s.slots (parent s.i)) (s.slots s.i) then
      up base r k (copy base d (parent s.i))
    else d

def down (base size : Nat) (r : Priority) : Nat → Saved → Saved
  | 0, d => d
  | k+1, d =>
    let s := localView base d
    if s.i < size/2 ∧ ¬r.first (s.slots s.i) (s.slots (best size r s)) then
      down base size r k (copy base d (best size r s))
    else d

theorem up_writes (ok : Safe width base size before pending d) (r : Priority) (k : Nat) :
    let after := up base r k d
    Safe width base size before pending after ∧
    localView base after = rise r k (localView base d) := by
  induction k generalizing d with
  | zero => exact ⟨ok, rfl⟩
  | succ k ih =>
    simp only [up, rise]
    split
    next move =>
      have lt : parent (localView base d).i < d.i := by
        have h : 0 < d.i := move.1
        simp only [localView, parent]
        omega
      have ne := Nat.ne_of_gt lt
      obtain ⟨safe, eq⟩ := ih (copy_safe ok (Nat.lt_trans lt ok.inside) ne)
      exact ⟨safe, by rw [eq, copy_view ne]⟩
    next => exact ⟨ok, rfl⟩

theorem down_writes (ok : Safe width base size before pending d) (r : Priority) (k : Nat) :
    let after := down base size r k d
    Safe width base size before pending after ∧
    localView base after = sink size r k (localView base d) := by
  induction k generalizing d with
  | zero => exact ⟨ok, rfl⟩
  | succ k ih =>
    simp only [down, sink]
    split
    next move =>
      obtain ⟨lt, dst⟩ := edge_bounds (best_child move.1 r).1
      have ne := Nat.ne_of_lt lt
      obtain ⟨safe, eq⟩ := ih (copy_safe ok dst ne)
      exact ⟨safe, by rw [eq, copy_view ne]⟩
    next => exact ⟨ok, rfl⟩

def write (base size : Nat) (r : Priority) (i : Nat) (a : Tables) :=
  finish base (down base size r 16 (up base r 16 (start base i a)))

structure Result (width base size : Nat) (r : Priority) (pending : Nat → Prop)
    (a b : Tables) : Prop where
  bounded (k : Nat) : k < width → b.slots k < width
  frame (k : Nat) : k < base ∨ base+size ≤ k → b.slots k = a.slots k
  inverse : Inverse width b.slots b.pos pending
  perm : (view size (region base b.slots)).Perm (view size (region base a.slots))
  order : Ordered size r (region base b.slots)

theorem repair_writes (limit : width ≤ 65536) (fits : base + size ≤ width)
    (bound : ∀ k < width, a.slots k < width)
    (inv : Inverse width a.slots a.pos (fun k => k = base+i ∨ pending k))
    (gap : Gap size r ⟨region base a.slots, i⟩) :
    Result width base size r pending a (write base size r i a) := by
  have init : Safe width base size a.slots pending (start base i a) := by
    refine ⟨fits, gap.inside, ?_, ?_, ?_⟩
    · rw [opening]; exact bound
    · rw [opening]; intros; rfl
    · rw [opening]; exact inv
  obtain ⟨safe, eq⟩ := up_writes init r 16
  obtain ⟨done, eq'⟩ := down_writes safe r 16
  obtain ⟨walk, _, order⟩ := repaired gap (by omega)
  have beginView : localView base (start base i a) = ⟨region base a.slots, i⟩ := by
    rw [localView, opening]; rfl
  rw [eq, beginView] at eq'
  have same : region base (write base size r i a).slots =
      (repair size r ⟨region base a.slots, i⟩).slots := congrArg Cursor.slots eq'
  refine ⟨done.bounded, done.frame, close_safe done, ?_, ?_⟩
  · rw [same]; exact slot_permutation walk
  · rw [same]; exact order

-- A strict boundary crossing swaps two entries without updating either
-- position. Repair the low half first, then the high half. `size` is
-- the rank; `other` counts the active positions beyond that rank.
def cross (size i j : Nat) (a : Tables) : Tables :=
  ⟨a.slots ∘ swap i (size+j), a.pos⟩
def both (size other : Nat) (key : Map) (i j : Nat) (a : Tables) :=
  write size other (minimum key) j
    (write 0 size (maximum key) i (cross size i j a))

variable {other : Nat} {key : Map}

theorem crossed_writes (limit : width ≤ 65536) (fits : size + other ≤ width)
    (bound : ∀ k < width, a.slots k < width)
    (inv : Inverse width a.slots a.pos (fun _ => False))
    (lo : Gap size (maximum key) ⟨region 0 (cross size i j a).slots, i⟩)
    (hi : Gap other (minimum key) ⟨region size (cross size i j a).slots, j⟩) :
    let after := both size other key i j a
    Inverse width after.slots after.pos (fun _ => False) ∧
    (∀ k < width, after.slots k < width) ∧
    (∀ k, size+other ≤ k → after.slots k = a.slots k) ∧
    Ordered size (maximum key) (region 0 after.slots) ∧
    Ordered other (minimum key) (region size after.slots) ∧
    (view size (region 0 after.slots)).Perm (view size (region 0 (cross size i j a).slots)) ∧
    (view other (region size after.slots)).Perm (view other (region size (cross size i j a).slots)) := by
  have il : i < size := lo.inside
  have jr : j < other := hi.inside
  have l : i < width := by omega
  have h : size + j < width := by omega
  let c := cross size i j a
  let b := write 0 size (maximum key) i c
  let z := both size other key i j a
  have first : Result width 0 size (maximum key) (fun k => k = size+j) c b := by
    apply repair_writes limit (by omega) _ _ lo
    · exact fun k hk => bound _ (swap_positions l h _ hk).1
    · rw [Nat.zero_add]
      exact crossed_maps inv l h
  have far : region size b.slots = region size c.slots :=
    funext fun k => first.frame _ (.inr (by omega))
  have second : Result width size other (minimum key) (fun _ => False) b z := by
    apply repair_writes limit fits first.bounded
    · simpa using first.inverse
    · rw [far]; exact hi
  have near (k) (hk : k < size) : region 0 z.slots k = region 0 b.slots k :=
    second.frame _ (.inl (by omega))
  have same : view size (region 0 z.slots) = view size (region 0 b.slots) :=
    List.map_congr_left fun k hk => near k (List.mem_range.mp hk)
  refine ⟨second.inverse, second.bounded, ?_, ?_, second.order, same ▸ first.perm, ?_⟩
  · intro k hk
    have e := second.frame k (.inr hk)
    have f := first.frame k (.inr (by omega))
    have fixed : swap i (size+j) k = k := by
      simp [swap, show k ≠ i by omega, show k ≠ size+j by omega]
    exact e.trans (f.trans (congrArg a.slots fixed))
  · intro p q edge
    obtain ⟨lt, inside⟩ := edge_bounds edge
    change (maximum key).first (region 0 z.slots p) (region 0 z.slots q)
    rw [near p (by omega), near q inside]
    exact first.order p q edge
  · rw [← far]; exact second.perm

theorem crossed_rank (limit : width ≤ 65536) (fits : size + other ≤ width)
    (bound : ∀ k < width, a.slots k < width)
    (inv : Inverse width a.slots a.pos (fun _ => False))
    (lo : Gap size (maximum key) ⟨region 0 (cross size i j a).slots, i⟩)
    (hi : Gap other (minimum key) ⟨region size (cross size i j a).slots, j⟩)
    (raw : RollingOrder.Keys)
    (part : Split raw size (view size (key ∘ region 0 (cross size i j a).slots),
      view other (key ∘ region size (cross size i j a).slots))) :
    let after := both size other key i j a
    (RollingOrder.sorted raw)[size-1]? = some (key (after.slots 0)) ∧
    ∀ k < width, after.pos (after.slots k) = k := by
  obtain ⟨done, _, _, order, _, left, right⟩ := crossed_writes limit fits bound inv lo hi
  refine ⟨?_, fun k hk => (locate done hk).1⟩
  have edges := max_edges _ _ order
  have l := left.map key
  have h := right.map key
  simp only [view, List.map_map] at l h
  cases size with
  | zero => exact False.elim (Nat.not_lt_zero _ lo.inside)
  | succ n =>
    rw [List.range_succ_eq_map, List.map_cons, ← List.range_succ_eq_map] at l
    rw [view, List.range_succ_eq_map, List.map_cons] at edges
    exact repaired_rank part l h edges

end HeapWrites
