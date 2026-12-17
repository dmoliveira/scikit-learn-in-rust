import TargetBlend

namespace TargetMass

open TargetBlend

-- For a nonempty category let x be its class frequency, p the training
-- frequency. The common-count blend (n*x+p)/(n+1) sums to one. Subtract
-- the adaptive answer: the difference is n/(n+1) times `loss` below.
def denom (n : Rat) (z : Column) := n * variance z.2 + variance z.1
def loss (n : Rat) (z : Column) :=
  (z.1-z.2)*(z.1-z.2)*(1-z.1-z.2) / denom n z

def Small (z : Column) := 0 ≤ z.1 ∧ 0 < z.2 ∧ z.1+z.2 < 1
def Interior (z : Column) := 0 ≤ z.1 ∧ z.1 ≤ 1 ∧ 0 < z.2 ∧ z.2 < 1
def complement (z : Column) : Column := (1-z.1, 1-z.2)

variable {n t : Rat} {z u : Column}

private theorem square (d : Rat) : 0 ≤ d*d := by
  by_cases h : 0 ≤ d
  · exact Rat.mul_nonneg h h
  · have neg : 0 ≤ -d := by grind
    have := Rat.mul_nonneg neg neg
    grind

private theorem cancel {x y d : Rat} (nz : d ≠ 0) (eq : x*d = y*d) : x = y := by
  have := Rat.mul_inv_cancel _ nz
  grind

private theorem positive (hn : 0 < n) (ok : Interior z) : 0 < denom n z := by
  have a := Rat.mul_pos hn (variance_pos ok.2.2.1 ok.2.2.2)
  have b : 0 ≤ variance z.1 := Rat.mul_nonneg ok.1 (by have := ok.2.1; grind)
  unfold denom
  grind

theorem column_loss (hn : 0 < n) (ok : Interior z) :
    (n+1) * adaptive n z = n*z.1 + z.2 - n * loss n z := by
  have nz := Rat.ne_of_gt (positive hn ok)
  have a : adaptive n z * denom n z =
      z.1*(n * variance z.2) + z.2 * variance z.1 := by
    rw [adaptive, ite_eq_right (Rat.ne_of_gt (variance_pos ok.2.2.1 ok.2.2.2))]
    exact Rat.div_mul_cancel nz
  have b : loss n z * denom n z = (z.1-z.2)*(z.1-z.2)*(1-z.1-z.2) :=
    Rat.div_mul_cancel nz
  apply cancel nz
  have distribute (x y d : Rat) : (x-y)*d = x*d-y*d := by grind
  rw [Rat.mul_assoc, distribute, Rat.mul_assoc n (loss n z), a, b]
  unfold denom variance
  grind

theorem loss_complement (n : Rat) (z : Column) :
    loss n (complement z) = -loss n z := by
  have same : denom n (complement z) = denom n z := by
    simp only [denom, variance, complement]
    grind
  rw [loss, loss, same, Rat.div_def, Rat.div_def]
  simp only [complement]
  grind

-- A column with x+p>1 may have a negative loss. Its complement is
-- small. To compare this aggregate with the other individual columns,
-- write the small-column loss as (x-p)^2 / budget.
def budget (n : Rat) (z : Column) := denom n z / (1-z.1-z.2)
def rate (n : Rat) (z : Column) := n + (n+1) * (z.1/(1-z.1-z.2))

theorem small_budget (hn : 0 < n) (ok : Small z) :
    0 < budget n z ∧ loss n z * budget n z = (z.1-z.2)*(z.1-z.2) := by
  obtain ⟨hx, hp, lt⟩ := ok
  have pos := positive hn (z := z) ⟨hx, by grind, hp, by grind⟩
  have gap : 0 < 1-z.1-z.2 := by grind
  refine ⟨Rat.mul_pos pos (Rat.inv_pos.mpr gap), ?_⟩
  rw [budget, Rat.div_def (denom n z), ← Rat.mul_assoc, loss,
    Rat.div_mul_cancel (Rat.ne_of_gt pos), Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt gap),
    Rat.mul_one]

theorem small_loss (hn : 0 < n) (ok : Small z) :
    0 ≤ loss n z ∧ (loss n z = 0 ↔ z.1 = z.2) := by
  obtain ⟨pos, eq⟩ := small_budget hn ok
  refine ⟨Rat.le_of_mul_le_mul_right ?_ pos, ?_⟩
  · rw [Rat.zero_mul, eq]
    exact square _
  · rw [show loss n z = 0 ↔ loss n z * budget n z = 0 from
      (by simp [Rat.mul_eq_zero, Rat.ne_of_gt pos]), eq, Rat.mul_eq_zero]
    grind

theorem budget_linear (n : Rat) (ok : Small z) :
    budget n z = z.1 + rate n z * z.2 := by
  have nz : 1-z.1-z.2 ≠ 0 := by have := ok.2.2; grind
  have fraction := Rat.div_mul_cancel (a := z.1) nz
  apply cancel nz
  rw [budget, Rat.div_mul_cancel nz]
  unfold rate denom variance
  grind

-- If at least two remaining classes have positive training frequency,
-- their individual p's are strictly smaller than the aggregate P.
-- For a mixed category X>0 this makes every linear bound strict.
theorem larger_rate (hn : 0 < n) (small : Small z) (all : Small u)
    (mixed : 0 < u.1) (localLe : z.1 ≤ u.1) (priorLt : z.2 < u.2) :
    rate n z < rate n u := by
  have gu : 0 < 1-u.1-u.2 := by have := all.2.2; grind
  have gz : 0 < 1-z.1-z.2 := by have := small.2.2; grind
  have positive : 0 < u.1/(1-u.1-u.2) := Rat.mul_pos mixed (Rat.inv_pos.mpr gu)
  have lt := Rat.mul_lt_mul_of_pos_left
    (show 1-u.1-u.2 < 1-z.1-z.2 by grind) positive
  rw [Rat.div_mul_cancel (Rat.ne_of_gt gu)] at lt
  have ratios : z.1/(1-z.1-z.2) < u.1/(1-u.1-u.2) := by
    apply Rat.lt_of_mul_lt_mul_right _ (Rat.le_of_lt gz)
    rw [Rat.div_mul_cancel (Rat.ne_of_gt gz)]
    grind
  have := Rat.mul_lt_mul_of_pos_left ratios (show 0 < n+1 by grind)
  unfold rate
  grind

-- Complete the square at slope t. The lower bound is linear in the
-- two frequencies once the aggregate's rate is used for every class.
def line (n t : Rat) (u z : Column) :=
  2*t*(z.1-z.2) - t*t*(z.1 + rate n u * z.2)

theorem tangent (hn : 0 < n) (small : Small z) (t : Rat) :
    line n t z z ≤ loss n z := by
  obtain ⟨pos, eq⟩ := small_budget hn small
  have := square (z.1-z.2-t*budget n z)
  apply Rat.le_of_mul_le_mul_right _ pos
  rw [line, ← budget_linear n small, eq]
  grind

theorem strict_tangent (hn : 0 < n) (small : Small z) (nz : t ≠ 0)
    (lt : rate n z < rate n u) : line n t u z < loss n z := by
  have sq : 0 < t*t := Rat.lt_of_le_of_ne (square t)
    (Ne.symm (by simp [Rat.mul_eq_zero, nz]))
  have gap := Rat.mul_lt_mul_of_pos_right lt small.2.1
  have strict := Rat.mul_lt_mul_of_pos_left gap sq
  have weak := tangent hn small t
  unfold line at weak ⊢
  grind

theorem tangent_at (hn : 0 < n) (all : Small u) :
    let t := (u.1-u.2)/budget n u
    line n t u u = loss n u := by
  intro t
  obtain ⟨pos, eq⟩ := small_budget hn all
  have hit : t * budget n u = u.1-u.2 := Rat.div_mul_cancel (Rat.ne_of_gt pos)
  apply cancel (Rat.ne_of_gt pos)
  rw [line, ← budget_linear n all, eq]
  grind

abbrev Block := List Column
def totals (zs : Block) : Column := ((zs.map Prod.fst).sum, (zs.map Prod.snd).sum)
def Present (zs : Block) := ∀ z ∈ zs, 0 ≤ z.1 ∧ 0 < z.2
def Pure (zs : Block) := ∀ z ∈ zs, z.1 = 0 ∨ z.1 = 1
def Matched (zs : Block) := ∀ z ∈ zs, z.1 = z.2

variable {zs ys : Block}

private theorem sum_perm (p : zs.Perm ys) (f : Column → Rat) :
    (zs.map f).sum = (ys.map f).sum := by
  rw [List.sum_eq_foldl, List.sum_eq_foldl]
  exact (p.map f).foldl_eq' (by intros; grind) _

private theorem extract (mem : z ∈ zs) : ∃ ys, zs.Perm (z :: ys) := by
  obtain ⟨a, b, rfl⟩ := List.mem_iff_append.mp mem
  exact ⟨_, List.perm_middle⟩

private theorem sums (p : zs.Perm (z :: ys)) :
    (totals zs).1 = z.1 + (totals ys).1 ∧ (totals zs).2 = z.2 + (totals ys).2 := by
  simp only [totals, sum_perm p, List.map_cons, List.sum_cons, and_self]

private theorem rest (ok : Present zs) (p : zs.Perm (z :: ys)) : Present ys :=
  fun _ h => ok _ (p.symm.subset (List.mem_cons_of_mem _ h))

private theorem total_bounds (ok : Present zs) :
    0 ≤ (totals zs).1 ∧ 0 ≤ (totals zs).2 ∧ (zs ≠ [] → 0 < (totals zs).2) := by
  induction zs with
  | nil => simp [totals]
  | cons z zs ih =>
    have head := ok z List.mem_cons_self
    have tail := ih (rest ok (.refl _))
    have eq := sums (List.Perm.refl (z :: zs))
    grind

theorem frequency_bounds (ok : Present zs) (many : 2 ≤ zs.length) (mem : z ∈ zs) :
    z.1 ≤ (totals zs).1 ∧ z.2 < (totals zs).2 := by
  obtain ⟨ys, p⟩ := extract mem
  have nonempty : ys ≠ [] := by
    rw [p.length_eq, List.length_cons] at many
    exact List.length_pos_iff.mp (by omega)
  have bounds := total_bounds (rest ok p)
  have eq := sums p
  grind

theorem linear_sum (n t : Rat) (u : Column) (zs : Block) :
    (zs.map (line n t u)).sum = line n t u (totals zs) := by
  induction zs with
  | nil => simp [totals, line]; grind
  | cons z zs ih =>
    rw [List.map_cons, List.sum_cons, ih]
    simp only [line, totals, List.map_cons, List.sum_cons]
    grind

private theorem sum_strict {f g : Column → Rat} (nonempty : zs ≠ [])
    (less : ∀ z ∈ zs, f z < g z) : (zs.map f).sum < (zs.map g).sum := by
  induction zs with
  | nil => contradiction
  | cons z zs ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp less
    rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
    by_cases empty : zs = []
    · simpa [empty, Rat.add_zero] using head
    · specialize ih empty tail
      grind

-- The common tangent chosen at the aggregate is exact there and strictly
-- below every small component. No comparison of rounded weights is needed.
theorem split_loss (hn : 0 < n) (ok : Present zs) (many : 2 ≤ zs.length)
    (all : Small (totals zs)) (mixed : 0 < (totals zs).1)
    (diff : (totals zs).1 ≠ (totals zs).2) :
    loss n (totals zs) < (zs.map (loss n)).sum := by
  let u := totals zs
  let t := (u.1-u.2)/budget n u
  have nz : t ≠ 0 := by
    have eq : t * budget n u = u.1-u.2 :=
      Rat.div_mul_cancel (Rat.ne_of_gt (small_budget hn all).1)
    intro zero
    rw [zero, Rat.zero_mul] at eq
    apply diff
    change u.1 = u.2
    grind
  have tangentEq : line n t u u = loss n u := tangent_at hn all
  rw [← tangentEq, ← linear_sum]
  apply sum_strict (List.length_pos_iff.mp (by omega))
  intro z mem
  obtain ⟨lo, pos⟩ := ok z mem
  obtain ⟨hx, hp⟩ := frequency_bounds ok many mem
  have small : Small z := ⟨lo, pos, by have := all.2.2; grind⟩
  exact strict_tangent hn small nz (larger_rate hn small all mixed hx hp)

theorem small_block (hn : 0 < n) (small : ∀ z ∈ zs, Small z) :
    0 ≤ (zs.map (loss n)).sum ∧ ((zs.map (loss n)).sum = 0 ↔ Matched zs) := by
  induction zs with
  | nil => simp [Matched]
  | cons z zs ih =>
    obtain ⟨head, tail⟩ := List.forall_mem_cons.mp small
    have a := small_loss hn head
    have b := ih tail
    have eq : Matched (z :: zs) ↔ z.1 = z.2 ∧ Matched zs := List.forall_mem_cons
    rw [List.map_cons, List.sum_cons, eq]
    grind

private theorem total_one (norm : unit zs) :
    (totals zs).1 = 1 ∧ (totals zs).2 = 1 := norm

private theorem positive_small (hn : 0 < n) (small : ∀ z ∈ zs, Small z)
    (diff : ¬Matched zs) : 0 < (zs.map (loss n)).sum := by
  have := small_block hn small
  grind

-- With at least three present classes, at most one can have x+p ≥ 1.
-- If that column incurs a negative loss, its complement is the sum of
-- at least two small columns. Splitting that complement more than pays
-- for the negative term unless the category has only one class.
theorem strict_loss (hn : 0 < n) (ok : Present zs) (norm : unit zs)
    (many : 3 ≤ zs.length) (mixed : ¬Pure zs) (diff : ¬Matched zs) :
    0 < (zs.map (loss n)).sum := by
  by_cases small : ∀ z ∈ zs, z.1+z.2 < 1
  · exact positive_small hn (fun z mem => ⟨(ok z mem).1, (ok z mem).2, small z mem⟩) diff
  obtain ⟨z, mem, big⟩ : ∃ z ∈ zs, ¬z.1+z.2 < 1 := by
    apply Classical.byContradiction
    exact fun none => small fun z mem => Classical.byContradiction fun h => none ⟨z, mem, h⟩
  obtain ⟨ys, p⟩ := extract mem
  have two : 2 ≤ ys.length := by
    rw [p.length_eq, List.length_cons] at many
    omega
  have tail := rest ok p
  have agg : totals ys = complement z := by
    obtain ⟨a, b⟩ := sums p
    rw [(total_one norm).1] at a
    rw [(total_one norm).2] at b
    exact Prod.ext (by simp only [complement]; grind) (by simp only [complement]; grind)
  have restSmall (v) (hv : v ∈ ys) : Small v := by
    obtain ⟨hx, hp⟩ := frequency_bounds tail two hv
    rw [agg] at hx hp
    simp only [complement] at hx hp
    exact ⟨(tail v hv).1, (tail v hv).2, by grind⟩
  rw [sum_perm p, List.map_cons, List.sum_cons]
  by_cases zero : z.1+z.2 = 1 ∨ z.1 = z.2
  · have noLoss : loss n z = 0 := by
      rcases zero with h | h
      · rw [loss, show 1-z.1-z.2 = 0 by grind, Rat.mul_zero, Rat.div_def, Rat.zero_mul]
      · rw [loss, h, Rat.sub_self, Rat.zero_mul, Rat.zero_mul, Rat.div_def, Rat.zero_mul]
    rw [noLoss, Rat.zero_add]
    apply positive_small hn restSmall
    intro matched
    have eq : (totals ys).1 = (totals ys).2 := congrArg List.sum (List.map_congr_left matched)
    rw [agg] at eq
    simp only [complement] at eq
    apply diff
    intro v hv
    rcases List.mem_cons.mp (p.subset hv) with rfl | h
    · grind
    · exact matched v h
  have bounds := total_bounds tail
  have xPos : 0 < (totals ys).1 := by
    have hx := bounds.1
    by_cases absent : (totals ys).1 = 0
    · exfalso
      apply mixed
      intro v hv
      rcases List.mem_cons.mp (p.subset hv) with rfl | h
      · right
        rw [agg] at absent
        simp only [complement] at absent
        grind
      · left
        have := (frequency_bounds tail two h).1
        have := (tail v h).1
        grind
    · grind
  have yPos := bounds.2.2 (List.length_pos_iff.mp (by omega))
  have lt : (totals ys).1 + (totals ys).2 < 1 := by
    rw [agg]
    simp only [complement]
    grind
  have ne : (totals ys).1 ≠ (totals ys).2 := by
    rw [agg]
    simp only [complement]
    grind
  have pays := split_loss hn tail two ⟨bounds.1, yPos, lt⟩ xPos ne
  rw [agg, loss_complement] at pays
  grind

private theorem inside (ok : Present zs) (norm : unit zs) (many : 2 ≤ zs.length)
    (mem : z ∈ zs) : Interior z := by
  have bounds := frequency_bounds ok many mem
  rw [(total_one norm).1, (total_one norm).2] at bounds
  exact ⟨(ok z mem).1, bounds.1, (ok z mem).2, bounds.2⟩

theorem row_loss (hn : 0 < n) (ok : Present zs) (norm : unit zs) (many : 2 ≤ zs.length) :
    (n+1) * (zs.map (adaptive n)).sum = n+1 - n * (zs.map (loss n)).sum := by
  have terms (vs : Block) (sub : vs ⊆ zs) :
      (n+1) * (vs.map (adaptive n)).sum =
        n*(vs.map Prod.fst).sum + (vs.map Prod.snd).sum - n*(vs.map (loss n)).sum := by
    induction vs with
    | nil => simp; grind
    | cons z vs ih =>
      have term := column_loss hn (inside ok norm many (sub List.mem_cons_self))
      specialize ih (fun _ hv => sub (List.mem_cons_of_mem _ hv))
      simp only [List.map_cons, List.sum_cons]
      grind
  simpa only [norm.1, norm.2, Rat.mul_one] using terms zs (fun _ h => h)

theorem two_classes (hn : 0 < n) (ok : Present zs) (norm : unit zs) (few : zs.length ≤ 2) :
    (zs.map (adaptive n)).sum = 1 := by
  cases zs with
  | nil => have := norm.1; simp at this
  | cons z zs =>
    cases zs with
    | nil =>
      have hp := norm.2
      simp [Rat.add_zero] at hp
      simp [adaptive, hp, variance, Rat.sub_self, Rat.add_zero]
    | cons y ys =>
      have empty : ys = [] := by
        simp only [List.length_cons] at few
        exact List.length_eq_zero_iff.mp (by omega)
      subst ys
      have same : y = complement z := by
        have h := norm
        simp [unit, Rat.add_zero] at h
        exact Prod.ext (by simp only [complement]; grind) (by simp only [complement]; grind)
      have eq := row_loss hn ok norm (by simp)
      have zero : ([z,y].map (loss n)).sum = 0 := by
        rw [same]
        simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, loss_complement]
        grind
      rw [zero] at eq
      apply cancel (show n+1 ≠ 0 by grind)
      grind

theorem unchanged (hn : 0 < n) (ok : Interior z)
    (easy : z.1 = 0 ∨ z.1 = 1 ∨ z.1 = z.2) : adaptive n z = z.1 := by
  have nz := Rat.ne_of_gt (positive hn ok)
  rw [adaptive, ite_eq_right (Rat.ne_of_gt (variance_pos ok.2.2.1 ok.2.2.2))]
  apply cancel nz
  unfold denom at nz
  rw [blend, denom, Rat.div_mul_cancel nz]
  unfold variance
  grind

theorem present_mass (hn : 0 < n) (ok : Present zs) (norm : unit zs) :
    (zs.map (adaptive n)).sum ≤ 1 ∧
    ((zs.map (adaptive n)).sum = 1 ↔ zs.length ≤ 2 ∨ Pure zs ∨ Matched zs) := by
  by_cases few : zs.length ≤ 2
  · rw [two_classes hn ok norm few]
    exact ⟨Rat.le_refl, iff_of_true rfl (.inl few)⟩
  have many : 2 ≤ zs.length := by omega
  by_cases easy : Pure zs ∨ Matched zs
  · have same : zs.map (adaptive n) = zs.map Prod.fst := by
      apply List.map_congr_left
      intro z mem
      apply unchanged hn (inside ok norm many mem)
      rcases easy with pure | matched
      · have := pure z mem; grind
      · exact .inr (.inr (matched z mem))
    rw [same, norm.1]
    exact ⟨Rat.le_refl, iff_of_true rfl (.inr easy)⟩
  · obtain ⟨mixed, diff⟩ := not_or.mp easy
    have paid := Rat.mul_pos hn (strict_loss hn ok norm (by omega) mixed diff)
    have eq := row_loss hn ok norm many
    have lt : (zs.map (adaptive n)).sum < 1 := by
      apply Rat.lt_of_mul_lt_mul_right _ (show 0 ≤ n+1 by grind)
      grind
    exact ⟨Rat.le_of_lt lt, iff_of_false (by grind) (not_or.mpr ⟨few, not_or.mpr ⟨mixed, diff⟩⟩)⟩

-- Class columns absent from an entire training complement are present
-- in the output dictionary. They contribute zero and do not count as
-- separate classes when deciding whether the block sums to one.
def support (zs : Block) := zs.filter fun z => decide (0 < z.2)
def Valid (zs : Block) := ∀ z ∈ zs, 0 ≤ z.1 ∧ 0 ≤ z.2 ∧ (z.2 = 0 → z.1 = 0)

private theorem keep (ok : Valid zs) (f : Column → Rat) (atZero : f (0,0) = 0) :
    ((support zs).map f).sum = (zs.map f).sum := by
  induction zs with
  | nil => rfl
  | cons z zs ih =>
    specialize ih (fun _ h => ok _ (List.mem_cons_of_mem _ h))
    by_cases pos : 0 < z.2
    · simp [support, pos] at ih ⊢
      rw [ih]
    · have zero : z.2 = 0 := by have := (ok z List.mem_cons_self).2.1; grind
      have both : z = (0,0) := Prod.ext ((ok z List.mem_cons_self).2.2 zero) zero
      simp [support, both, atZero, Rat.zero_add] at ih ⊢
      exact ih

theorem drop_absent (ok : Valid zs) (n : Rat) :
    ((support zs).map (adaptive n)).sum = (zs.map (adaptive n)).sum :=
  keep ok _ (by simp [adaptive, variance])

theorem adaptive_mass (hn : 0 < n) (ok : Valid zs) (norm : unit zs) :
    (zs.map (adaptive n)).sum ≤ 1 ∧
      ((zs.map (adaptive n)).sum = 1 ↔ (support zs).length ≤ 2 ∨ Pure zs ∨ Matched zs) := by
  have present : Present (support zs) := by
    intro z mem
    obtain ⟨h, pos⟩ := List.mem_filter.mp mem
    exact ⟨(ok _ h).1, of_decide_eq_true pos⟩
  have normalized : unit (support zs) :=
    ⟨(keep ok Prod.fst rfl).trans norm.1, (keep ok Prod.snd rfl).trans norm.2⟩
  have all (f : Column → Prop) (zero : f (0,0)) :
      (∀ z ∈ support zs, f z) ↔ ∀ z ∈ zs, f z := by
    refine ⟨?_, fun h z mem => h z (List.mem_filter.mp mem).1⟩
    intro h z mem
    by_cases pos : 0 < z.2
    · exact h z (List.mem_filter.mpr ⟨mem, decide_eq_true pos⟩)
    · have hp : z.2 = 0 := by have := (ok z mem).2.1; grind
      rw [show z = (0,0) from Prod.ext ((ok z mem).2.2 hp) hp]
      exact zero
  have result := present_mass hn present normalized
  rw [drop_absent ok, Pure, Matched, all _ (.inl rfl), all (fun z => z.1 = z.2) rfl] at result
  exact result

end TargetMass
