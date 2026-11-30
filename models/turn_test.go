package models_test

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/models"
)

func seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

// TestKnownTurnRateMatchesStoneSoup compares F and Q with Stone Soup's
// KnownTurnRate over random turn rates (both signs, from 1e-4 to 2 rad/s, so
// that the small-angle branch is exercised), noise coefficients and step
// lengths including zero.
func TestKnownTurnRateMatchesStoneSoup(t *testing.T) {
	var file fixtures.TurnFile
	if err := fixtures.LoadPhase6("turn", &file); err != nil {
		t.Fatal(err)
	}
	var worstF, worstQ float64
	for i, c := range file.Cases {
		m, err := models.NewKnownTurnRate(c.Qx, c.Qy, c.Omega)
		if err != nil {
			t.Fatal(err)
		}
		f := m.Jacobian(mat.NewVecDense(4, nil), seconds(c.Dt))
		q := m.Covar(seconds(c.Dt))
		for r := 0; r < 4; r++ {
			for col := 0; col < 4; col++ {
				df := math.Abs(f.At(r, col)-c.F[r][col]) / (1 + math.Abs(c.F[r][col]))
				dq := math.Abs(q.At(r, col)-c.Q[r][col]) / (1 + math.Abs(c.Q[r][col]))
				worstF, worstQ = math.Max(worstF, df), math.Max(worstQ, dq)
				if df > 1e-12 || dq > 1e-12 {
					t.Fatalf("case %d (ω=%g dt=%g): F[%d][%d]=%.15g Stone Soup %.15g, Q %.15g Stone Soup %.15g",
						i, c.Omega, c.Dt, r, col, f.At(r, col), c.F[r][col], q.At(r, col), c.Q[r][col])
				}
			}
		}
	}
	t.Logf("%d cases agree with Stone Soup %s: worst relative difference F %.2g, Q %.2g", len(file.Cases), file.StoneSoupVer, worstF, worstQ)
}

// The model must do what a coordinated turn does, independent of Stone Soup: the
// speed is conserved, the heading rotates by ω·dt, and the path is the circle
// of radius v/|ω| around the centre (x − vy/ω, y + vx/ω), to the left of the velocity.
func TestKnownTurnRateIsACoordinatedTurn(t *testing.T) {
	const omega = 0.2
	m, _ := models.NewKnownTurnRate(0.01, 0.01, omega)
	x := mat.NewVecDense(4, []float64{10, 3, -4, 1.5})
	speed := math.Hypot(3, 1.5)
	cx, cy := 10-1.5/omega, -4+3/omega
	radius := speed / omega
	cur := mat.Vector(x)
	heading := math.Atan2(1.5, 3)
	for step := 1; step <= 50; step++ {
		cur = m.Function(cur, seconds(0.37))
		if v := math.Hypot(cur.AtVec(1), cur.AtVec(3)); math.Abs(v-speed) > 1e-12 {
			t.Fatalf("step %d: speed %v, want %v", step, v, speed)
		}
		if r := math.Hypot(cur.AtVec(0)-cx, cur.AtVec(2)-cy); math.Abs(r-radius) > 1e-9 {
			t.Fatalf("step %d: %.12g from the centre, want the radius %.12g", step, r, radius)
		}
		want := heading + omega*0.37*float64(step)
		got := math.Atan2(cur.AtVec(3), cur.AtVec(1))
		if d := math.Remainder(got-want, 2*math.Pi); math.Abs(d) > 1e-9 {
			t.Fatalf("step %d: heading %v, want %v", step, got, want)
		}
	}
	// A full circle brings the state back, to within what a time.Duration can
	// express: it has nanosecond resolution, and 1 ns at 3.4 m/s is 3.4e-9 m.
	period := 2 * math.Pi / omega
	back := m.Function(x, seconds(period))
	for i := 0; i < 4; i++ {
		if math.Abs(back.AtVec(i)-x.AtVec(i)) > 1e-8 {
			t.Errorf("after a full turn component %d is %v, want %v", i, back.AtVec(i), x.AtVec(i))
		}
	}
}

// With no turn the model is two constant-velocity axes, exactly, including for
// rates so small that dividing by ω would lose everything.
func TestKnownTurnRateWithoutTurnIsConstantVelocity(t *testing.T) {
	cvx, _ := models.NewConstantVelocity(0.3)
	cvy, _ := models.NewConstantVelocity(0.7)
	cv, _ := models.NewCombined(cvx, cvy)
	x := mat.NewVecDense(4, []float64{1, 2, 3, 4})
	for _, omega := range []float64{0, 1e-12, -1e-9, 1e-7} {
		m, _ := models.NewKnownTurnRate(0.3, 0.7, omega)
		for _, dt := range []float64{0, 0.5, 3} {
			got, want := m.Function(x, seconds(dt)), cv.Function(x, seconds(dt))
			for i := 0; i < 4; i++ {
				if math.Abs(got.AtVec(i)-want.AtVec(i)) > 1e-6*math.Max(1, dt) {
					t.Errorf("ω=%g dt=%g: component %d = %.12g, constant velocity gives %.12g", omega, dt, i, got.AtVec(i), want.AtVec(i))
				}
			}
			for i := 0; i < 4; i++ {
				for j := 0; j < 4; j++ {
					if a, b := m.Covar(seconds(dt)).At(i, j), cv.Covar(seconds(dt)).At(i, j); math.Abs(a-b) > 1e-14 {
						t.Errorf("Q[%d][%d] = %v, constant velocity gives %v", i, j, a, b)
					}
				}
			}
		}
	}
}

func TestKnownTurnRateValidation(t *testing.T) {
	for _, c := range []struct{ qx, qy, w float64 }{
		{-1, 0, 1}, {0, -1, 1}, {math.NaN(), 0, 1}, {0, math.Inf(1), 1}, {0, 0, math.NaN()}, {0, 0, math.Inf(-1)},
	} {
		if _, err := models.NewKnownTurnRate(c.qx, c.qy, c.w); err == nil {
			t.Errorf("%+v accepted", c)
		}
	}
	m, _ := models.NewKnownTurnRate(0.1, 0.1, 0.3)
	if m.NDim() != 4 {
		t.Errorf("NDim = %d", m.NDim())
	}
	defer func() {
		if recover() == nil {
			t.Error("a state of the wrong length should panic, as for the other models")
		}
	}()
	m.Function(mat.NewVecDense(3, nil), time.Second)
}
