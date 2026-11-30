package fixtures

import (
	"math"
	"testing"
)

func TestLoadAll(t *testing.T) {
	cases := []struct {
		name  string
		steps int
	}{
		{"kf_cv_2d", 30},
		{"ekf_bearing_range", 30},
		{"ekf_bearing_wrap", 15},
		{"ukf_bearing_range", 30},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, err := Load(tc.name)
			if err != nil {
				t.Fatal(err)
			}
			if f.Name != tc.name {
				t.Errorf("name = %q, want %q", f.Name, tc.name)
			}
			if f.StoneSoupVer == "" {
				t.Error("missing stonesoup_version")
			}
			if len(f.Steps) != tc.steps {
				t.Fatalf("steps = %d, want %d", len(f.Steps), tc.steps)
			}
			n := len(f.Prior.Mean)
			if n != 4 || len(f.StateOrder) != 4 {
				t.Fatalf("state dim = %d, order = %v, want 4", n, f.StateOrder)
			}
			for k, s := range f.Steps {
				if len(s.Prediction.Mean) != n || len(s.Posterior.Mean) != n {
					t.Fatalf("step %d: mean length mismatch", k)
				}
				if len(s.Posterior.Covar) != n || len(s.Prediction.Covar) != n {
					t.Fatalf("step %d: covar size mismatch", k)
				}
			}
		})
	}
}

// The wrap fixture exists to exercise bearings crossing +/-pi.
func TestWrapFixtureCrossesPi(t *testing.T) {
	f, err := Load("ekf_bearing_wrap")
	if err != nil {
		t.Fatal(err)
	}
	var pos, neg bool
	for _, s := range f.Steps {
		b := s.Detection[0]
		pos = pos || b > 2.5
		neg = neg || b < -2.5
		if math.Abs(b) > math.Pi {
			t.Errorf("bearing %v outside [-pi, pi]", b)
		}
	}
	if !pos || !neg {
		t.Error("bearing does not cross +/-pi")
	}
}
