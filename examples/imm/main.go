// Following a manoeuvring target with an IMM.
//
// A target flies straight for 20 s, turns for 20 s at 0.15 rad/s (about 8.6°
// per second), then flies straight again. A constant-velocity Kalman filter
// tuned for the straight legs loses it in the turn. An IMM runs three filters in
// parallel (constant velocity, a left turn, a right turn) and weighs them by how
// well each explains the measurements; the program prints those weights as the
// target manoeuvres and compares the position error of the two filters.
//
//	go run ./examples/imm
package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
)

var t0 = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

func main() {
	const omega = 0.15 // rad/s; the turn the modes are built for
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	straight, err := models.NewCombined(cvx, cvy)
	check(err)
	left, err := models.NewKnownTurnRate(0.05, 0.05, omega)
	check(err)
	right, err := models.NewKnownTurnRate(0.05, 0.05, -omega)
	check(err)
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{9, 0, 0, 9}))
	check(err)
	updater, err := filter.NewKalmanUpdater(sensor)
	check(err)

	mode := func(tm models.TransitionModel) filter.Mode {
		p, err := filter.NewKalmanPredictor(tm)
		check(err)
		return filter.Mode{Predictor: p, Updater: updater}
	}
	// π[i][j] is the probability of moving from mode i to mode j in one step:
	// targets mostly keep doing what they do, and go from a turn back to
	// straight flight more readily than the reverse.
	imm, err := filter.NewIMM([]filter.Mode{mode(straight), mode(left), mode(right)}, [][]float64{
		{0.94, 0.03, 0.03},
		{0.06, 0.94, 0.00},
		{0.06, 0.00, 0.94},
	})
	check(err)
	cvOnly, err := filter.NewKalmanPredictor(straight)
	check(err)

	rng := rand.New(rand.NewPCG(3, 4))
	truth := run(rng, straight, left)

	prior, err := state.NewGaussianState(mat.NewVecDense(4, []float64{0, 20, 0, 0}),
		mat.NewSymDense(4, []float64{9, 0, 0, 0, 0, 1, 0, 0, 0, 0, 9, 0, 0, 0, 0, 1}), t0)
	check(err)
	cur, err := filter.NewIMMState([]state.GaussianState{prior, prior, prior}, []float64{0.8, 0.1, 0.1})
	check(err)
	kf := prior

	fmt.Println("time  phase     mode probabilities (straight / left / right)   position error: IMM, constant velocity")
	var seIMM, seKF float64
	for k := 1; k < len(truth); k++ {
		now := t0.Add(time.Duration(k) * time.Second)
		z := mat.NewVecDense(2, []float64{truth[k].AtVec(0) + rng.NormFloat64()*3, truth[k].AtVec(2) + rng.NormFloat64()*3})
		det, err := state.NewDetection(z, now, sensor)
		check(err)

		cur, err = imm.Update(imm.Predict(cur, now), det)
		check(err)
		kf, err = updater.Update(cvOnly.Predict(kf, now), det)
		check(err)

		est := cur.Combined()
		eI := math.Hypot(est.Mean.AtVec(0)-truth[k].AtVec(0), est.Mean.AtVec(2)-truth[k].AtVec(2))
		eK := math.Hypot(kf.Mean.AtVec(0)-truth[k].AtVec(0), kf.Mean.AtVec(2)-truth[k].AtVec(2))
		seIMM, seKF = seIMM+eI*eI, seKF+eK*eK
		if k%4 == 0 {
			phase := "straight"
			if k > 20 && k <= 40 {
				phase = "turning "
			}
			fmt.Printf("%3ds %s  %.2f / %.2f / %.2f                          %5.1f m, %5.1f m\n",
				k, phase, cur.Probs[0], cur.Probs[1], cur.Probs[2], eI, eK)
		}
	}
	n := float64(len(truth) - 1)
	fmt.Printf("\nRMS position error over the run: IMM %.1f m, constant-velocity filter %.1f m\n", math.Sqrt(seIMM/n), math.Sqrt(seKF/n))
}

// run simulates the target: 20 s straight, 20 s turning left, 20 s straight.
func run(rng *rand.Rand, straight, left models.TransitionModel) []mat.Vector {
	var truth []mat.Vector
	from := mat.Vector(mat.NewVecDense(4, []float64{0, 20, 0, 0}))
	for i, tm := range []models.TransitionModel{straight, left, straight} {
		path, err := simulate.Path("x", tm, from, t0, time.Second, 20, rng)
		check(err)
		if i == 0 {
			truth = append(truth, path[0].State)
		}
		for k := 1; k < len(path); k++ {
			truth = append(truth, path[k].State)
		}
		from = path[20].State
	}
	return truth
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
