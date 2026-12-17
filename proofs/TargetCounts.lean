import TargetRefits
import DocumentCounts

namespace TargetCounts

open TargetEncoding TargetBlock TargetCells TargetSplits
open DocumentCounts (tally term_count)

-- Both histograms use the full class axis, including zero cells.
-- Each row increments one slot, even when binary output skips slot zero.
structure Count where
  n : Nat
  hits : Nat
  deriving DecidableEq, Repr

def hist (y : Nat → Nat) (rows : List Nat) (c : Nat) : Count :=
  ⟨rows.length, tally (rows.map y) c⟩

def remove (total part : Count) : Count :=
  ⟨total.n - part.n, total.hits - part.hits⟩

def outside (d y : Nat → Nat) (rows : List Nat) (i c : Nat) :=
  remove (hist y rows c) (hist y (rows.filter fun j => d j == d i) c)

def stats (a : Count) : Summary (Rat × Rat) :=
  let h : Rat := a.hits
  ⟨a.n, h / a.n, h * (a.n - a.hits : Nat) / a.n⟩

variable {n i c f k : Nat} {d y z : Nat → Nat} {rows other : List Nat}
  {p : Nat → CrossFit.Fold} {model : Plan} {field : Field}

theorem bounded (y : Nat → Nat) (rows : List Nat) (c : Nat) :
    (hist y rows c).hits ≤ (hist y rows c).n := by
  simp only [hist, term_count]
  simpa using (List.count_le_length (a := c) (l := rows.map y))

theorem perm (same : rows.Perm other) (y : Nat → Nat) (c : Nat) :
    hist y rows c = hist y other c := by
  simp only [hist, term_count, same.length_eq, (same.map y).count_eq]

-- Unlike floating-point subtraction, both subtractions are exact,
-- including when the whole category or the whole class is held out.
theorem subtraction (y : Nat → Nat) (rows held train : List Nat) (c : Nat)
    (parts : (held ++ train).Perm rows) :
    (hist y held c).n ≤ (hist y rows c).n ∧
    (hist y held c).hits ≤ (hist y rows c).hits ∧
    remove (hist y rows c) (hist y held c) = hist y train c := by
  rw [← perm parts]
  simp [hist, remove, term_count, List.count_append]

theorem recount (d y : Nat → Nat) (rows : List Nat) (i c : Nat) :
    outside d y rows i c = hist y (training d i rows) c :=
  (subtraction y rows _ _ c (List.filter_append_perm (fun j => d j == d i) rows)).2.2

-- The actual slice handed to the counting loop is the unique run
-- containing i. If its length equals the whole slice, even the histogram
-- buffer can be reused without a second pass.
theorem counted_run (sorted : Sorted d rows) (inside : i ∈ rows) (y : Nat → Nat) (c : Nat) :
    ∃ g ∈ runs d rows, g.key = d i ∧ i ∈ g.rows ∧
      let part := if g.rows.length = rows.length then hist y rows c else hist y g.rows c
      remove (hist y rows c) part = hist y (training d i rows) c := by
  obtain ⟨left, g, right, split, key, _, eq, _⟩ := fold_complement d rows sorted i inside
  refine ⟨g, by simp [split], key, by simp [eq, inside], ?_⟩
  have sub : g.rows.Sublist rows := eq ▸ List.filter_sublist
  split
  · next same =>
    have all := sub.eq_of_length same
    rw [← recount, outside, ← eq, all]
  · rw [eq, ← recount]; rfl

theorem isolated (same : ∀ j ∈ rows, d j ≠ d i → y j = z j) (c : Nat) :
    outside d y rows i c = outside d z rows i c := by
  have eq : (training d i rows).map y = (training d i rows).map z := by
    apply List.map_congr_left
    intro j hj
    obtain ⟨mem, ne⟩ := List.mem_filter.mp hj
    exact same j mem (bne_iff_ne.mp ne)
  rw [recount, recount, hist, hist, eq]

theorem indicator (y : Nat → Nat) (rows : List Nat) (c : Nat) :
    stats (hist y rows c) = moments ((rows.map y).map (bit c)) := by
  have sq : ((rows.map y).map (bit c)).map (fun x => x*x) = (rows.map y).map (bit c) := by
    rw [List.map_map]
    exact List.map_congr_left fun j _ => by simp [bit]; split <;> simp
  cases rows with
  | nil => simp [stats, hist, moments, term_count, Rat.div_def, Rat.sub_self]
  | cons a rows =>
    let ys := (a :: rows).map y
    have le : ys.count c ≤ (a :: rows).length := by simpa [ys] using
      (List.count_le_length (a := c) (l := ys))
    have diff := congrArg (fun n : Nat => (n : Rat)) (Nat.sub_add_cancel le)
    rw [Rat.natCast_add] at diff
    have nz : ((a :: rows).length : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.mpr (by simp))
    have mul := Rat.mul_inv_cancel _ nz
    simp only [stats, hist, moments, sq, term_count, List.length_map, bit_sum, Rat.div_def]
    unfold ys at diff
    grind

theorem train_counts (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (order : rows.Perm (List.range n)) (y : Nat → Nat) (c : Nat) :
    outside d y rows i c = hist y (p f).train c := by
  rw [recount, perm (TargetRefits.training_rows done hf test order)]

theorem peer_counts (done : assign n p k = some d) (hf : f < k) (test : i ∈ (p f).test)
    (order : rows.Perm (List.range n)) (y : Nat → Nat) (field : Field) (c : Nat) :
    outside d y (peers field rows (field.key i)) i c =
      hist y (peers field (p f).train (field.key i)) c := by
  rw [recount]
  exact perm (TargetRefits.category_rows done hf test order field.key) _ _

-- A table row and a held-out row use the same estimator on different
-- counts. Unknown categories ignore their counts, even if nonempty.
def resolve (smooth : Option Rat) (known : Bool) (group prior : Count) :=
  if known && group.n != 0 then estimate smooth (stats group) (stats prior)
  else (stats prior).data.1

def read (m : Plan) (a : Field) (i c : Nat) :=
  resolve m.smooth (decide (a.key i ∈ a.keys))
    (outside m.fold m.y (peers a a.order (a.key i)) i c)
    (outside m.fold m.y m.order i c)

theorem direct (m : Plan) (a : Field) (rows : List Nat) (x c : Nat) :
    resolve m.smooth (decide (x ∈ a.keys)) (hist m.y (peers a rows x) c)
      (hist m.y rows c) = refit m a rows x c := by
  simp only [resolve, indicator, refit, fitted, bit_mean]
  simp [hist]

theorem held_count (done : assign model.n p k = some model.fold) (hf : f < k)
    (test : i ∈ (p f).test) (ok : Valid model field) (c : Nat) :
    read model field i c = refit model field (p f).train (field.key i) c := by
  rw [read, peer_counts done hf test ok.allKeys, train_counts done hf test ok.allRows, direct]

theorem same_callback (done : assign model.n p k = some model.fold) (hf : f < k)
    (test : i ∈ (p f).test) (ok : Valid model field) (c : Nat) :
    some (read model field i c) = TargetCells.held model field i c := by
  rw [held_count done hf test ok, TargetRefits.explicit_class done hf test ok]

theorem saved_count (ok : Valid model field) {slot : Nat} (col : model.axis[slot]? = some c)
    (x : Nat) :
    TargetTable.query field.keys (snapshot model field) (prior model) x slot =
      some (resolve model.smooth (decide (x ∈ field.keys))
        (hist model.y (peers field field.order x) c) (hist model.y model.order c)) := by
  have same : (peers field field.order x).Perm (peers field (List.range model.n) x) :=
    ok.allKeys.filter _
  rw [full_lookup ok col, perm same, perm ok.allRows, direct]

-- Direct equality of counts gives the same answer even for a rounded
-- deterministic final step. There is no order-sensitive recurrence left.
theorem same_counts {V : Type} (post : Count → Count → V)
    {a b : List Nat} {c e : Nat} (group : (a.map y).count c = (a.map y).count e)
    (total : (b.map y).count c = (b.map y).count e) :
    post (hist y a c) (hist y b c) = post (hist y a e) (hist y b e) := by
  simp only [hist, term_count, group, total]

theorem prior_slot {width : Nat} (hf : f < k) (hc : c < width) :
    f*width+c < k*width ∧ WindowGrid.split width (f*width+c) = (f,c) :=
  WindowGrid.address hf hc

end TargetCounts
