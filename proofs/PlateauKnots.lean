import KnotCurve

namespace PlateauKnots

open KnotCurve

-- The stack is in reverse order. Blocks contribute their first and
-- last locations at the *clipped* height, even for a singleton block.
def save (st : List Point) (p : Point) : List Point :=
  match st with
  | [] => [p]
  | b :: rest =>
    if b.1 = p.1 then st else
    match rest with
    | [] => p :: st
    | a :: _ => if b.2 = p.2 ∧ a.2 = p.2 then p :: rest else p :: st

def pack (ps : List Point) := (ps.foldl save []).reverse
def Ready (ps : List Point) := ps.Pairwise fun a b => a.1 < b.1 ∨ a = b

variable {a b c : Point} {st xs ys ps : List Point}

theorem ordered (ok : Ready ps) : Ordered ps :=
  ok.imp (by intro a b h; grind)

theorem retained (st : List Point) (p : Point) : (save st p).Sublist (p :: st) := by
  cases st with
  | nil => exact List.Sublist.refl _
  | cons b rest =>
    simp only [save.eq_def]
    split
    · exact (List.Sublist.refl _).cons _
    · cases rest with
      | nil => exact List.Sublist.refl _
      | cons a tail =>
        simp only
        split
        · exact ((List.Sublist.refl _).cons b).cons_cons _
        · exact List.Sublist.refl _

private theorem subsequence (st ps : List Point) :
    (ps.foldl save st).reverse.Sublist (st.reverse ++ ps) := by
  induction ps generalizing st with
  | nil => simp
  | cons p ps ih =>
    apply (ih (save st p)).trans
    simpa using (retained st p).reverse.append (List.Sublist.refl ps)

theorem positions (ps : List Point) : (pack ps).Sublist ps :=
  subsequence [] ps

theorem size (ps : List Point) : (pack ps).length ≤ ps.length :=
  (positions ps).length_le

-- A query preceding a prefix can also interpolate *into* its successor.
-- Preserve the successor's first knot, not just its evaluated function.
def eval (q : Rat) : List Point → Rat
  | [] => 0
  | a :: rest => scan q a rest

structure Same (xs ys : List Point) : Prop where
  first : xs.head? = ys.head?
  last : xs.getLast? = ys.getLast?
  values : ∀ q, eval q xs = eval q ys

theorem prepend (pre : List Point) (eq : Same xs ys) :
    Same (pre ++ xs) (pre ++ ys) := by
  induction pre with
  | nil => exact eq
  | cons p pre ih =>
    simp only [List.cons_append]
    refine ⟨rfl, by rw [List.getLast?_cons, List.getLast?_cons, ih.last], fun q => ?_⟩
    have first := ih.first
    have value := ih.values q
    generalize pre ++ xs = l at first value ⊢
    generalize pre ++ ys = r at first value ⊢
    cases l <;> cases r <;> simp only [List.head?_cons, List.head?_nil, Option.some.injEq] at first
    · rfl
    · contradiction
    · contradiction
    · subst_vars
      simp only [eval, scan] at value ⊢
      rw [value]

theorem duplicate (a : Point) (ps : List Point) :
    Same (a :: ps) (a :: a :: ps) := by
  refine ⟨rfl, (List.getLast?_cons_cons).symm, fun q => ?_⟩
  by_cases lt : q < a.1
  · simp only [eval, below lt]
  · exact (skip (Rat.not_lt.mp lt) (Rat.not_lt.mp lt) ps).symm

-- Removing the middle point leaves both sloping outer edges unchanged.
-- All three possible inner intervals have the same value.
theorem interior (bc : b.1 ≤ c.1) (x : a.2 = b.2) (y : b.2 = c.2)
    (ps : List Point) : Same (a :: c :: ps) (a :: b :: c :: ps) := by
  refine ⟨rfl, by simp only [List.getLast?_cons_cons], fun q => ?_⟩
  simp only [eval, scan, constant q x, constant q y, constant q (x.trans y)]
  grind

private theorem step (st : List Point) (p : Point) (ps : List Point)
    (ok : Ready (st.reverse ++ p :: ps)) :
    Same ((save st p).reverse ++ ps) (st.reverse ++ p :: ps) := by
  cases st with
  | nil => exact ⟨rfl, rfl, fun _ => rfl⟩
  | cons b st =>
    simp only [List.reverse_cons, List.append_assoc, List.singleton_append] at ok ⊢
    have bp := (List.pairwise_cons.mp (List.pairwise_append.mp ok).2.1).1 p List.mem_cons_self
    simp only [save.eq_def]
    split
    · have : b = p := by grind
      subst p
      simp only [List.reverse_cons, List.append_assoc, List.singleton_append]
      exact prepend _ (duplicate _ _)
    · cases st with
      | nil => exact ⟨rfl, rfl, fun _ => rfl⟩
      | cons a st =>
        simp only [List.reverse_cons, List.append_assoc, List.singleton_append] at ok ⊢
        split
        · simp only [List.reverse_cons, List.append_assoc, List.singleton_append]
          exact prepend _ (interior (by grind) (by grind) (by grind) _)
        · simp only [List.reverse_cons, List.append_assoc, List.singleton_append]
          exact ⟨rfl, rfl, fun _ => rfl⟩

theorem equivalent (ok : Ready ps) : Same (pack ps) ps := by
  suffices go : ∀ st, Ready (st.reverse ++ ps) →
      Same (ps.foldl save st).reverse (st.reverse ++ ps) from go [] ok
  clear ok
  induction ps with
  | nil =>
    intro st _
    simp only [List.foldl_nil, List.append_nil]
    exact ⟨rfl, rfl, fun _ => rfl⟩
  | cons p ps ih =>
    intro st ok
    have sub : ((save st p).reverse ++ ps).Sublist (st.reverse ++ p :: ps) := by
      simpa using (retained st p).reverse.append (List.Sublist.refl ps)
    have first := step st p ps ok
    have next := ih (save st p) (List.Pairwise.sublist sub ok)
    exact ⟨next.first.trans first.first, next.last.trans first.last,
      fun q => (next.values q).trans (first.values q)⟩

theorem read_eval (q : Rat) (ok : Ready ps) : read q ps = eval q ps := by
  cases ps with
  | nil => rw [KnotCurve.read, upper_slot q (ordered ok)]; rfl
  | cons a ps => exact read_scan _ (ordered ok)

theorem lookup (q : Rat) (ok : Ready ps) : read q (pack ps) = read q ps := by
  have ready : Ready (pack ps) := List.Pairwise.sublist (positions ps) ok
  rw [read_eval q ready, read_eval q ok, (equivalent ok).values]

-- A compact stack has no adjacent duplicate location or interior
-- plateau knot. Replaying such a stack requires only pushes.
def Clean : List Point → Prop
  | [] => True
  | p :: st => save st p = p :: st ∧ Clean st

theorem no_duplicate (clean : Clean (b :: a :: st)) : a.1 ≠ b.1 := by
  intro h
  have eq := (Clean.eq_2 .. ▸ clean).1
  simp [save.eq_def, h] at eq

theorem no_interior (clean : Clean (c :: b :: a :: st)) (bc : b.2 = c.2) : a.2 ≠ c.2 := by
  intro ac
  have eq := (Clean.eq_2 .. ▸ clean).1
  simp [save.eq_def, no_duplicate clean, bc, ac] at eq

private theorem clean_step (ok : Ready (st.reverse ++ c :: ps)) (clean : Clean st) :
    Clean (save st c) := by
  cases st with
  | nil => exact ⟨rfl, trivial⟩
  | cons b st =>
    by_cases eq : b.1 = c.1
    · simpa [save.eq_def, eq]
    cases st with
    | nil =>
      have push : save [b] c = [c,b] := by simp [save.eq_def, eq]
      rw [push]
      exact ⟨push, clean⟩
    | cons a st =>
      by_cases flat : b.2 = c.2 ∧ a.2 = c.2
      · have replace : save (b :: a :: st) c = c :: a :: st := by
          simp [save.eq_def, eq, flat]
        have ac : a.1 ≠ c.1 := by
          have sorted := ordered ok
          simp only [List.reverse_cons, List.append_assoc, List.singleton_append] at sorted
          have order := (List.pairwise_append.mp sorted).2.1
          have ab := (List.pairwise_cons.mp order).1 b List.mem_cons_self
          have bc := (List.pairwise_cons.mp (List.pairwise_cons.mp order).2).1 c List.mem_cons_self
          grind
        rw [replace]
        refine ⟨?_, clean.2⟩
        cases st with
        | nil => simp [save.eq_def, ac]
        | cons d st =>
          have ne := no_interior clean (flat.2.trans flat.1.symm)
          simp [save.eq_def, ac, ← flat.1, ne]
      · have push : save (b :: a :: st) c = c :: b :: a :: st := by
          simp [save.eq_def, eq, flat]
        rw [push]
        exact ⟨push, clean⟩

theorem compact (ok : Ready ps) : Clean (pack ps).reverse := by
  suffices go : ∀ st, Ready (st.reverse ++ ps) → Clean st → Clean (ps.foldl save st) by
    rw [pack, List.reverse_reverse]
    exact go [] ok trivial
  clear ok
  induction ps with
  | nil => exact fun _ _ h => h
  | cons p ps ih =>
    intro st ok clean
    have sub : ((save st p).reverse ++ ps).Sublist (st.reverse ++ p :: ps) := by
      simpa using (retained st p).reverse.append (List.Sublist.refl ps)
    exact ih (save st p) (List.Pairwise.sublist sub ok) (clean_step ok clean)

theorem idempotent (ok : Ready ps) : pack (pack ps) = pack ps := by
  have replay (xs : List Point) (clean : Clean xs) : xs.reverse.foldl save [] = xs := by
    induction xs with
    | nil => rfl
    | cons p xs ih =>
      rw [List.reverse_cons, List.foldl_append, ih clean.2]
      exact clean.1
  have h := replay _ (compact ok)
  rw [List.reverse_reverse] at h
  exact (congrArg List.reverse h).trans (List.reverse_reverse _)

theorem strict (ok : Ready ps) : Strict (pack ps) := by
  have sorted : Ordered (pack ps) := List.Pairwise.sublist (positions ps) (ordered ok)
  have go (st : List Point) (order : Ordered st.reverse) (clean : Clean st) :
      Strict st.reverse := by
    unfold Ordered at order
    unfold Strict
    rw [List.pairwise_reverse] at order ⊢
    induction st with
    | nil => exact List.Pairwise.nil
    | cons c st ih =>
      obtain ⟨le, tail⟩ := List.pairwise_cons.mp order
      have earlier := ih tail clean.2
      refine List.pairwise_cons.mpr ⟨?_, earlier⟩
      cases st with
      | nil => simp
      | cons b st =>
        have lt := Rat.lt_of_le_of_ne (le b List.mem_cons_self) (no_duplicate clean)
        refine List.forall_mem_cons.mpr ⟨lt, fun p hp => ?_⟩
        have := (List.pairwise_cons.mp earlier).1 p hp
        grind
  simpa only [List.reverse_reverse] using go _ (by simpa) (compact ok)

end PlateauKnots
