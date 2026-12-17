import PlateauKnots
import Normalization

namespace PlateauRead

open KnotCurve PlateauKnots

-- The PAVA stack already omits the interiors of its blocks. After
-- clipping, several consecutive blocks can become one plateau. Compare
-- both reductions with expanding *every* block onto its source locations.
structure Block where
  start : Rat
  middle : List Rat
  stop : Rat
  height : Rat

abbrev Limit := Rat → Rat

def Block.all (f : Limit) (b : Block) : List Point :=
  (b.start :: b.middle ++ [b.stop]).map (·, f b.height)

def Block.ends (f : Limit) (b : Block) : List Point :=
  [(b.start, f b.height), (b.stop, f b.height)]

def expanded (f : Limit) (bs : List Block) := bs.flatMap (Block.all f)
def edges (f : Limit) (bs : List Block) := bs.flatMap (Block.ends f)
def stored (f : Limit) (bs : List Block) := pack (edges f bs)

variable {f : Limit} {bs : List Block} {xs ys zs : List Point}

theorem trans (h : Same xs ys) (k : Same ys zs) : Same xs zs :=
  ⟨h.first.trans k.first, h.last.trans k.last, fun q => (h.values q).trans (k.values q)⟩

theorem subset (f : Limit) (bs : List Block) : (edges f bs).Sublist (expanded f bs) := by
  induction bs with
  | nil => exact List.Sublist.refl _
  | cons b bs ih =>
    have one : (b.ends f).Sublist (b.all f) := by
      unfold Block.ends Block.all
      simp only [List.cons_append, List.map_cons, List.map_append, List.map_nil]
      exact (List.sublist_append_right _ _).cons_cons _
    exact one.append ih

-- With the same height throughout, collapse from right to left. The
-- suffix may begin on another plateau or with a second copy of the end.
theorem trim (a c y : Rat) (mid : List Rat) (tail : List Point)
    (bound : ∀ t ∈ mid, t ≤ c) :
    Same ((a,y) :: (c,y) :: tail)
      ((a,y) :: (mid.map (·, y) ++ (c,y) :: tail)) := by
  induction mid generalizing a with
  | nil => exact ⟨rfl, rfl, fun _ => rfl⟩
  | cons b mid ih =>
    obtain ⟨le, rest⟩ := List.forall_mem_cons.mp bound
    exact trans (interior (a := (a,y)) (b := (b,y)) (c := (c,y)) le rfl rfl tail)
      (prepend [(a,y)] (ih b rest))

theorem skip_blocks (ok : Ready (expanded f bs)) : Same (edges f bs) (expanded f bs) := by
  induction bs with
  | nil => exact ⟨rfl, rfl, fun _ => rfl⟩
  | cons b bs ih =>
    obtain ⟨head, tail, _⟩ := List.pairwise_append.mp ok
    have le : ∀ t ∈ b.middle, t ≤ b.stop := by
      have ord := ordered (ps := b.all f) head
      simp only [Block.all, List.map_append] at ord
      intro t ht
      exact (List.pairwise_append.mp ord).2.2 (t, f b.height) (by simp [ht])
        (b.stop, f b.height) (by simp)
    apply trans (prepend (b.ends f) (ih tail))
    simpa [expanded, Block.all, Block.ends] using trim b.start b.stop (f b.height) b.middle
      (expanded f bs) le

theorem full_table (ok : Ready (expanded f bs)) : Same (stored f bs) (expanded f bs) :=
  trans (equivalent (List.Pairwise.sublist (subset f bs) ok)) (skip_blocks ok)

theorem strict_table (ok : Ready (expanded f bs)) : Strict (stored f bs) :=
  strict (List.Pairwise.sublist (subset f bs) ok)

theorem storage (f : Limit) (bs : List Block) :
    (stored f bs).length ≤ 2 * bs.length := by
  have count : (edges f bs).length = 2 * bs.length := by
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      rw [show edges f (b :: bs) = b.ends f ++ edges f bs by rfl,
        List.length_append, ih, List.length_cons]
      simp only [Block.ends, List.length_cons, List.length_nil]
      omega
  rw [← count]
  exact size _

theorem score (q : Rat) (ok : Ready (expanded f bs)) :
    read q (stored f bs) = read q (expanded f bs) := by
  have ready : Ready (stored f bs) := (strict_table ok).imp (fun lt => Or.inl lt)
  rw [read_eval q ready, read_eval q ok, (full_table ok).values]

-- The policy applies only to a domain of positive width. A singleton
-- location (even if repeated) defines a constant on all finite queries.
inductive Policy where | clip | nan | raise
inductive Answer where | value (y : Rat) | missing | reject
  deriving BEq

def query (mode : Policy) (q : Rat) (ps : List Point) : Answer :=
  match ps.head?, ps.getLast? with
  | some a, some b =>
    if a.1 = b.1 then .value a.2
    else if q < a.1 ∨ b.1 < q then
      match mode with
      | .nan => .missing
      | .raise => .reject
      | .clip => .value (read q ps)
    else .value (read q ps)
  | _, _ => .reject

theorem policy (mode : Policy) (q : Rat) (ok : Ready (expanded f bs)) :
    query mode q (stored f bs) = query mode q (expanded f bs) := by
  simp only [query.eq_def, (full_table ok).first, (full_table ok).last, score q ok]

theorem singleton (mode : Policy) (q x y : Rat) :
    query mode q (pack [(x,y), (x,y)]) = .value y := by
  simp [pack, save, query]

theorem half_tie (q : Rat) (ok : Ready (expanded f bs))
    (tie : read q (expanded f bs) = 1/2) :
    Normalization.first 2 (Normalization.binary (read q (stored f bs))) = 0 := by
  have half := Rat.div_mul_cancel (a := 1) (b := 2) (by decide)
  rw [score q ok, tie, (Normalization.binary_row _ (by grind) (by grind)).2]
  grind

-- Apply the same function to the entire vector: this includes per-row
-- normalization, its zero-mass fallback, and any fixed label ranking.
theorem response {α : Type} (post : List Rat → α) (row : List (Rat × List Block))
    (ok : ∀ p ∈ row, Ready (expanded f p.2)) :
    post (row.map fun p => read p.1 (stored f p.2)) =
      post (row.map fun p => read p.1 (expanded f p.2)) := by
  apply congrArg post
  exact List.map_congr_left fun p hp => score p.1 (ok p hp)

end PlateauRead
