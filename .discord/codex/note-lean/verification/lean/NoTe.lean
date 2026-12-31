import Std

/-!
# Signed division and integer layouts

The layout laws cover coalescing, distribution and bounded evaluation with
positive extents. See check.py for the Rust bridge to the independent specs.
-/

namespace NoTe

/-- Exact range of a signed NoTe integer, embedded in the mathematical integers. -/
abbrev Fits (z : Int) : Prop := -2147483648 ≤ z ∧ z < 2147483648

/-- The two failures mandated for signed Rust division and remainder. -/
abbrev Invalid (a b : Int) : Prop := b = 0 ∨ (b = -1 ∧ a = -2147483648)

/-- Failure or the mathematical floor quotient and its matching remainder. -/
def spec (a b : Int) : Option (Int × Int) :=
  if Invalid a b then none else some (a.fdiv b, a.fmod b)

/-- Both outputs fit, even if negating an input would overflow a Rust integer. -/
theorem resultFits {a b : Int} (ha : Fits a) (hb : Fits b) (h : ¬ Invalid a b) :
    Fits (a.fdiv b) ∧ Fits (a.fmod b) := by
  by_cases hp : 0 < b
  · have h₁ := Int.fmod_nonneg_of_pos a hp
    have h₂ := Int.fmod_lt_of_pos a hp
    rw [Int.fdiv_eq_ediv_of_nonneg a (by omega : 0 ≤ b)]
    exact ⟨⟨(Int.le_ediv_iff_mul_le hp).2 (by omega),
      (Int.ediv_lt_iff_lt_mul hp).2 (by omega)⟩, by unfold Fits; omega⟩
  · have hn : 0 < -b := by omega
    have h₁ := Int.fmod_nonneg_of_pos (-a) hn
    have h₂ := Int.fmod_lt_of_pos (-a) hn
    rw [Int.neg_fmod_neg] at h₁ h₂
    rw [← Int.neg_fdiv_neg a b, Int.fdiv_eq_ediv_of_nonneg (-a) (by omega : 0 ≤ -b)]
    exact ⟨⟨(Int.le_ediv_iff_mul_le hn).2 (by omega),
      (Int.ediv_lt_iff_lt_mul hn).2 (by omega)⟩, by unfold Fits; omega⟩

/-- When truncation leaves a nonzero remainder with the wrong sign, move one
unit of the divisor from the quotient to the remainder. -/
abbrev Adjust (r b : Int) := r ≠ 0 ∧ ¬ (r < 0 ↔ b < 0)

/-- Relate Rust's truncating primitives to floor division for either divisor sign. -/
theorem rounding (a b : Int) (hb : b ≠ 0) :
    (if Adjust (a.tmod b) b then (a.tdiv b - 1, a.tmod b + b)
     else (a.tdiv b, a.tmod b)) = (a.fdiv b, a.fmod b) := by
  rw [Int.fdiv_eq_tdiv, Int.fmod_eq_tmod]
  by_cases hd : b ∣ a
  · simp [Adjust, hd, Int.tmod_eq_zero_of_dvd hd]
  have hr : a.tmod b ≠ 0 := fun h => hd (Int.dvd_of_tmod_eq_zero h)
  have hsign : a.tmod b < 0 ↔ a < 0 := by
    constructor
    · intro hr'
      exact Int.lt_of_not_ge (fun h => (Int.not_lt_of_ge (Int.tmod_nonneg b h)) hr')
    · intro ha
      have ht := Int.tmod_nonneg b (show 0 ≤ -a by omega)
      rw [Int.neg_tmod] at ht
      omega
  by_cases hp : 0 < b
  · simp [Adjust, hd, hr, hsign, Int.sign_eq_one_of_pos hp,
      Int.ofNat_natAbs_of_nonneg (Int.le_of_lt hp), Int.le_of_lt hp, Int.not_lt_of_ge (Int.le_of_lt hp)]
    by_cases ha : 0 ≤ a <;> simp [ha, show (a < 0) ↔ ¬ 0 ≤ a by omega]
  · have hn : b < 0 := by omega
    simp [Adjust, hd, hr, hsign, Int.sign_eq_neg_one_of_neg hn, hn,
      Int.toNat_of_nonpos (Int.le_of_lt hn), Int.not_le_of_gt hn]
    by_cases ha : 0 ≤ a <;> simp [ha]

/-- The intermediate machine quotient and remainder are representable as well. -/
theorem truncationFits {a b : Int} (ha : Fits a) (hb : Fits b) (h : ¬ Invalid a b) :
    Fits (a.tdiv b) ∧ Fits (a.tmod b) := by
  by_cases hd : b ∣ a
  · simpa [Int.fdiv_eq_tdiv, Int.fmod_eq_tmod, hd] using resultFits ha hb h
  have hunit : 1 < b.natAbs := by
    have h₁ : b ≠ 1 := by rintro rfl; exact hd (by simp)
    have h₂ : b ≠ -1 := by rintro rfl; exact hd (by simp)
    omega
  have hp : 0 < a.natAbs := by
    have : a ≠ 0 := by rintro rfl; exact hd (by simp)
    omega
  have hq : (a.tdiv b).natAbs < a.natAbs := by
    rw [Int.natAbs_tdiv]
    exact Nat.div_lt_self hp hunit
  have hr : (a.tmod b).natAbs < b.natAbs := by
    rw [Int.natAbs_tmod]
    exact Nat.mod_lt _ (by omega)
  unfold Fits
  omega

/-- Checked MIR asserts both overflow flags. Plain MIR additions/subtractions
return the signed low 32 bits. -/
def finish (checks : Bool) (x y : Int) : Option (Int × Int) :=
  if checks then
    if ¬ Fits x then none else
    if ¬ Fits y then none else some (x, y)
  else some ((Int32.ofInt x).toInt, (Int32.ofInt y).toInt)

private theorem finish_ok (checks : Bool) {x y : Int} (hx : Fits x) (hy : Fits y) :
    finish checks x y = some (x, y) := by
  cases checks
  · exact congrArg some (Prod.ext (Int32.toInt_ofInt_of_le hx.1 hx.2)
      (Int32.toInt_ofInt_of_le hy.1 hy.2))
  · simp [finish, hx, hy]

/-- A shared normal form for the generated MIR bodies. Both Div and Rem have
their own zero and overflow guards. check.py verifies definitional equality. -/
def flow (checks : Bool) (a b : Int) : Option (Int × Int) :=
  if b = 0 then none else
  if b = -1 ∧ a = -2147483648 then none else
  if b = 0 then none else
  if b = -1 ∧ a = -2147483648 then none else
  let q := a.tdiv b
  let r := a.tmod b
  if r ≠ 0 then
    if ¬ (r < 0 ↔ b < 0) then finish checks (q - 1) (r + b)
    else some (q, r)
  else some (q, r)

/-- Every input pair, including both failure cases, agrees with the floor specification. -/
theorem flow_spec (checks : Bool) {a b : Int} (ha : Fits a) (hb : Fits b) :
    flow checks a b = spec a b := by
  by_cases hz : b = 0
  · simp [flow, spec, Invalid, hz]
  by_cases ho : b = -1 ∧ a = -2147483648
  · simp [flow, spec, Invalid, ho]
  have hr := rounding a b hz
  have hf := resultFits ha hb (not_or_intro hz ho)
  simp only [flow, spec, ite_eq_right hz, ite_eq_right ho,
    ite_eq_right (show ¬ Invalid a b from not_or_intro hz ho)]
  by_cases hc : Adjust (a.tmod b) b
  · rw [ite_eq_left hc, Prod.mk.injEq] at hr
    simp only [ite_eq_left hc.1, ite_eq_left hc.2, hr.1, hr.2]
    exact finish_ok checks hf.1 hf.2
  · rw [ite_eq_right hc] at hr
    split
    · rename_i h
      rw [ite_eq_right (fun hs => hc ⟨h, hs⟩)]
      exact congrArg some hr
    · exact congrArg some hr

/-! ## Flat, positive integer layouts -/

/-- A mode has positive extent and arbitrary signed stride. -/
structure Axis where
  n : Int
  d : Int
  pos : 0 < n

/-- Empty tuples have one coordinate. -/
def size : List Axis → Int
  | [] => 1
  | m :: ms => m.n * size ms

/-- The first digit varies fastest. The last digit keeps the entire quotient. -/
def offset : List Axis → Int → Int
  | [], _ => 0
  | [m], i => i * m.d
  | m :: k :: ms, i => (i % m.n) * m.d + offset (k :: ms) (i / m.n)

/-- Span two adjacent modes using the first stride. -/
def merge (a b : Axis) : Axis := ⟨a.n * b.n, a.d, Int.mul_pos a.pos b.pos⟩

private theorem merge_offset (a b : Axis) (ms : List Axis) (h : b.d = a.n * a.d) (i : Int) :
    offset (a :: b :: ms) i = offset (merge a b :: ms) i := by
  have ha := Int.le_of_lt a.pos
  cases ms with
  | nil =>
    simp only [offset, merge, h]
    have := Int.emod_add_mul_ediv i a.n
    grind
  | cons c cs =>
    simp only [offset, merge, h, Int.ediv_mul_of_nonneg ha, Int.emod_def]
    grind

/-- Legal local coalescing steps and their closure under prefixes and sequencing.
Only ordinary coalescing can discard a final extent-one mode. -/
inductive Coalesces (extended : Bool) : List Axis → List Axis → Prop where
  | keep (xs) : Coalesces extended xs xs
  | join (a b ms) (h : b.d = a.n * a.d) :
      Coalesces extended (a :: b :: ms) (merge a b :: ms)
  | unit (a b ms) (h : a.n = 1) : Coalesces extended (a :: b :: ms) (b :: ms)
  | last (a) (h : a.n = 1) (ordinary : extended = false) : Coalesces extended [a] []
  | prepend (a) {xs ys} (step : Coalesces extended xs ys) :
      Coalesces extended (a :: xs) (a :: ys)
  | trans {xs ys zs} (l : Coalesces extended xs ys) (r : Coalesces extended ys zs) :
      Coalesces extended xs zs

/-- Even a singleton decomposes by quotient and remainder inside the domain. -/
private theorem prepend_offset (a : Axis) (xs : List Axis) (i : Int)
    (h : xs ≠ [] ∨ (0 ≤ i ∧ i < size (a :: xs))) :
    offset (a :: xs) i = i % a.n * a.d + offset xs (i / a.n) := by
  cases xs with
  | cons => rfl
  | nil =>
    simp [size] at h
    simp [offset, Int.emod_eq_of_lt h.1 h.2]

/-- Both policies preserve size and offsets on their promised domains. -/
theorem coalesces_sound {e : Bool} {xs ys : List Axis} (h : Coalesces e xs ys) :
    size xs = size ys ∧
    (e = true → (xs = [] ↔ ys = [])) ∧
    ∀ i, e = true ∨ (0 ≤ i ∧ i < size xs) → offset xs i = offset ys i := by
  induction h with
  | keep => simp
  | join a b ms h =>
    exact ⟨by simp [size, merge, Int.mul_assoc], by simp, fun i _ => merge_offset a b ms h i⟩
  | unit a b ms h => simp [size, offset, h]
  | last a h he =>
    simp [he, size, offset, h]
    intro i hi hi'
    have : i = 0 := by omega
    simp [this]
  | @prepend a xs ys _ ih =>
    obtain ⟨hs, he, ho⟩ := ih
    refine ⟨by simp [size, hs], by simp, ?_⟩
    intro i hi
    by_cases both : xs = [] ∧ ys = []
    · simp [both.1, both.2]
    have hn : xs ≠ [] ∨ (0 ≤ i ∧ i < size (a :: xs)) := by
      rcases hi with ht | hdom
      · exact .inl (fun hx => both ⟨hx, (he ht).mp hx⟩)
      · exact .inr hdom
    have hn' : ys ≠ [] ∨ (0 ≤ i ∧ i < size (a :: ys)) := by
      rcases hi with ht | hdom
      · exact .inl (fun hy => both ⟨(he ht).mpr hy, hy⟩)
      · exact .inr (by simpa only [size, hs] using hdom)
    rw [prepend_offset a xs i hn, prepend_offset a ys i hn', ho]
    apply hi.imp_right
    intro hdom
    exact ⟨Int.ediv_nonneg hdom.1 (Int.le_of_lt a.pos),
      (Int.ediv_lt_iff_lt_mul a.pos).2 (by simpa only [size, Int.mul_comm a.n] using hdom.2)⟩
  | trans _ _ ih₁ ih₂ =>
    exact ⟨ih₁.1.trans ih₂.1, fun h => (ih₁.2.1 h).trans (ih₂.2.1 h),
      fun i hi => (ih₁.2.2 i hi).trans (ih₂.2.2 i (by rwa [← ih₁.1]))⟩

/-- Correction to the first linear term at each stride discontinuity.
The prefix p is the product of extents before a. -/
private def jumps (p : Int) (a : Axis) (ms : List Axis) (i : Int) : Int :=
  match ms with
  | [] => 0
  | b :: bs => i / (p * a.n) * (b.d - a.n * a.d) + jumps (p * a.n) b bs i

private theorem expand (ms : List Axis) (a : Axis) (p i : Int) (hp : 0 < p) :
    offset (a :: ms) (i / p) = i / p * a.d + jumps p a ms i := by
  induction ms generalizing a p with
  | nil => simp [offset, jumps]
  | cons b bs ih =>
    rw [offset, jumps, Int.ediv_ediv_of_nonneg (Int.le_of_lt hp),
      ih b (p * a.n) (Int.mul_pos hp a.pos)]
    rw [Int.emod_def, Int.ediv_mul_of_nonneg (Int.le_of_lt hp)]
    grind

/-- Each right-hand mode contributes one signed integer. Only boundaries
where the slope changes require a bound on their combined residues. -/
def NoCarry (terms : List Int) (p : Int) (a : Axis) : List Axis → Prop
  | [] => True
  | b :: bs =>
      (b.d = a.n * a.d ∨ (terms.map (· % (p * a.n))).sum < p * a.n) ∧
      NoCarry terms (p * a.n) b bs

private theorem sum_div (xs : List Int) (n : Int) (hn : 0 < n)
    (h : (xs.map (· % n)).sum < n) :
    xs.sum / n = (xs.map (· / n)).sum := by
  have key : 0 ≤ (xs.map (· % n)).sum ∧
      xs.sum = (xs.map (· % n)).sum + n * (xs.map (· / n)).sum := by
    clear h
    induction xs with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons]
      have hr := Int.emod_nonneg x (Int.ne_of_gt hn)
      have := Int.emod_add_mul_ediv x n
      rw [Int.mul_add]
      constructor <;> omega
  rw [key.2, Int.add_mul_ediv_left _ _ (Int.ne_of_gt hn), Int.ediv_eq_zero_of_lt key.1 h]
  simp

private theorem sum_affine (xs : List Int) (f g : Int → Int) (d : Int) :
    (xs.map fun x => f x * d + g x).sum =
    (xs.map f).sum * d + (xs.map g).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih, Int.add_mul]
    omega

private theorem jumps_sum (xs : List Int) (ms : List Axis) (a : Axis) (p : Int)
    (hp : 0 < p) (h : NoCarry xs p a ms) :
    jumps p a ms xs.sum = (xs.map (jumps p a ms)).sum := by
  induction ms generalizing a p with
  | nil =>
    clear h
    induction xs with
    | nil => simp [jumps]
    | cons x xs ih => simpa [jumps] using ih
  | cons b bs ih =>
    rw [NoCarry] at h
    have hn := Int.mul_pos hp a.pos
    simp only [jumps, ih b _ hn h.2, sum_affine]
    rcases h.1 with hd | hr
    · simp [hd]
    · rw [sum_div xs _ hn hr]

/-- Distribution over any number of signed right-hand contributions follows
from the carry bound, independently of the algorithm computing that bound. -/
theorem distribute (a : Axis) (ms : List Axis) (xs : List Int) (h : NoCarry xs 1 a ms) :
    offset (a :: ms) xs.sum = (xs.map (offset (a :: ms))).sum := by
  have he : offset (a :: ms) = fun i => i * a.d + jumps 1 a ms i := by
    funext i
    simpa using expand ms a 1 i (by decide)
  simp only [he, jumps_sum xs ms a 1 (by decide) h]
  simpa using (sum_affine xs id (jumps 1 a ms) a.d).symm


/-! ## From integer interval bounds to a safe left-to-right dot product -/

/-- Negative and positive endpoint sums used by integer linear bounds. -/
def low : List Axis → Int
  | [] => 0
  | a :: xs => min 0 ((a.n - 1) * a.d) + low xs

/-- Largest endpoint sum. -/
def high : List Axis → Int
  | [] => 0
  | a :: xs => max 0 ((a.n - 1) * a.d) + high xs

private theorem encloses_zero (xs : List Axis) : low xs ≤ 0 ∧ 0 ≤ high xs := by
  induction xs with
  | nil => simp [low, high]
  | cons _ _ ih => rw [low, high]; omega

private theorem digit_range (a : Axis) (r : Int) (hr : 0 ≤ r) (hn : r < a.n) :
    min 0 ((a.n - 1) * a.d) ≤ r * a.d ∧ r * a.d ≤ max 0 ((a.n - 1) * a.d) := by
  have hs : r ≤ a.n - 1 := by omega
  by_cases h : 0 ≤ a.d
  · have := Int.mul_nonneg hr h
    have := Int.mul_le_mul_of_nonneg_right hs h
    omega
  · have ht : a.d ≤ 0 := by omega
    have := Int.mul_nonpos_of_nonneg_of_nonpos hr ht
    have := Int.mul_le_mul_of_nonpos_right hs ht
    omega

/-- A flat, checked reference evaluator. The last leaf consumes the entire
signed index. Products and partial sums are guarded separately. -/
def evaluate : List Axis → Int → Int → Option Int
  | [], _, acc => some acc
  | a :: xs, i, acc =>
    match (if xs.isEmpty then some (0, i) else flow true i a.n) with
    | none => none
    | some (q, r) =>
      let term := r * a.d
      if Fits term ∧ Fits (acc + term) then evaluate xs q (acc + term) else none

private theorem evaluate_aux (xs : List Axis) (i acc : Int)
    (hw : ∀ a ∈ xs, Fits a.n ∧ Fits a.d)
    (hi : Fits i) (hd : 0 ≤ i ∧ i < size xs)
    (ht : -2147483648 ≤ low xs ∧ high xs < 2147483648)
    (ha : -2147483648 ≤ acc + low xs ∧ acc + high xs < 2147483648) :
    evaluate xs i acc = some (acc + offset xs i) := by
  induction xs generalizing i acc with
  | nil => simp [evaluate, offset]
  | cons a xs ih =>
    have hn := a.pos
    have hr := Int.emod_nonneg i (Int.ne_of_gt hn)
    have hl := Int.emod_lt_of_pos i hn
    have hq : Fits (i / a.n) := by
      rw [← Int.fdiv_eq_ediv_of_nonneg i (Int.le_of_lt hn)]
      exact (resultFits hi (hw a (by simp)).1 (by omega)).1
    have hqr : (if xs.isEmpty then some (0, i) else flow true i a.n) = some (i / a.n, i % a.n) := by
      cases xs with
      | nil =>
        simp [size] at hd
        simp [Int.ediv_eq_zero_of_lt hd.1 hd.2, Int.emod_eq_of_lt hd.1 hd.2]
      | cons =>
        rw [flow_spec true hi (hw a (by simp)).1, spec, ite_eq_right (show ¬ Invalid i a.n by omega)]
        simp [Int.fdiv_eq_ediv_of_nonneg i (Int.le_of_lt hn),
              Int.fmod_eq_emod_of_nonneg i (Int.le_of_lt hn)]
    have hz := encloses_zero xs
    have hm := digit_range a _ hr hl
    rw [low, high] at ht ha
    have hs : Fits (i % a.n * a.d) ∧ Fits (acc + i % a.n * a.d) := by unfold Fits; omega
    rw [evaluate, hqr, prepend_offset a xs i (.inr hd)]
    simp only [ite_eq_left hs]
    rw [ih _ _ (fun b h => hw b (List.mem_cons_of_mem _ h)) hq, Int.add_assoc]
    · exact ⟨Int.ediv_nonneg hd.1 (Int.le_of_lt hn),
        (Int.ediv_lt_iff_lt_mul hn).2 (by simpa only [size, Int.mul_comm a.n] using hd.2)⟩
    · omega
    · omega

/-- Bounds on the full layout suffice for every intermediate product and sum.
No total-size-in-i32 assumption is needed for evaluation at a single index. -/
theorem evaluate_spec (xs : List Axis) (i : Int)
    (hw : ∀ a ∈ xs, Fits a.n ∧ Fits a.d)
    (hi : Fits i) (hd : 0 ≤ i ∧ i < size xs)
    (ht : -2147483648 ≤ low xs ∧ high xs < 2147483648) :
    evaluate xs i 0 = some (offset xs i) := by
  simpa using evaluate_aux xs i 0 hw hi hd ht (by simpa using ht)

/-! ## Boundaries of the claims -/

-- The last unit mode is observable outside the ordinary domain.
example : offset [⟨2, 1, by decide⟩, ⟨1, 7, by decide⟩] 2 ≠
    offset [⟨2, 1, by decide⟩] 2 := by decide

-- The cross-mode carry rejected by tests/diagnostics/composition_carry.rs.
example : let f := offset [⟨3, 1, by decide⟩, ⟨2, 8, by decide⟩]
          f (1 + 2) ≠ f 1 + f 2 := by decide

-- Equal mathematical offsets can have different checked intermediate products.
example : let xs : List Axis := [⟨3, 1, by decide⟩, ⟨2, 3, by decide⟩]
          let ys : List Axis := [⟨6, 1, by decide⟩]
          let i := -2147483648
          offset xs i = offset ys i ∧ evaluate xs i 0 = none ∧ evaluate ys i 0 = some i := by
  decide

#print axioms flow_spec
#print axioms truncationFits
#print axioms coalesces_sound
#print axioms distribute
#print axioms evaluate_spec
end NoTe
