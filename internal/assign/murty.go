package assign

import (
	"container/heap"
	"errors"
	"math"
)

// Solution is one assignment and its total cost, in the same form as Solve
// returns: Assignment[i] is the column of row i, or −1 for a row left
// unassigned (only when there are more rows than columns).
type Solution struct {
	Assignment []int
	Cost       float64
}

// KBest returns the k assignments of lowest total cost, cheapest first, by
// Murty's algorithm: each solution found splits the remaining solution space
// into disjoint subproblems (one pair forbidden, the pairs before it forced),
// whose optima are kept in a priority queue. Each subproblem is solved with
// Solve, so the contract is Solve's (rectangular matrices, +Inf for forbidden
// pairs). Fewer than k solutions are returned when fewer are feasible; none,
// with no error, when not even one is. Solutions of equal cost may come in
// either order.
func KBest(cost [][]float64, k int) ([]Solution, error) {
	if k < 0 {
		return nil, errors.New("assign: negative k")
	}
	if k == 0 {
		return nil, nil
	}
	n := len(cost)
	if n == 0 {
		return []Solution{{Assignment: nil, Cost: 0}}, nil
	}
	m := len(cost[0])
	for _, row := range cost {
		if len(row) != m {
			return nil, errors.New("assign: ragged cost matrix")
		}
	}
	// Work on the orientation in which every row is assigned.
	transposed := n > m
	work := cost
	if transposed {
		work = make([][]float64, m)
		for j := range work {
			work[j] = make([]float64, n)
			for i := 0; i < n; i++ {
				work[j][i] = cost[i][j]
			}
		}
	}
	rows, cols := len(work), 0
	if rows > 0 {
		cols = len(work[0])
	}

	var out []Solution
	pq := &murtyQueue{}
	root := &murtyNode{forced: map[int]int{}, forbidden: map[[2]int]bool{}}
	if !root.solve(work, rows, cols) {
		return nil, nil
	}
	if root.err != nil {
		return nil, root.err
	}
	heap.Push(pq, root)
	seq := 0

	for pq.Len() > 0 && len(out) < k {
		node := heap.Pop(pq).(*murtyNode)
		out = append(out, Solution{Assignment: orient(node.assignment, transposed, n), Cost: node.cost})

		// Partition the rest of this node's space. Rows already forced in the
		// node stay forced; the free rows are split in turn.
		forced := copyForced(node.forced)
		for r := 0; r < rows; r++ {
			if _, isForced := node.forced[r]; isForced {
				continue
			}
			child := &murtyNode{forced: copyForced(forced), forbidden: copyForbidden(node.forbidden)}
			child.forbidden[[2]int{r, node.assignment[r]}] = true
			if child.solve(work, rows, cols) {
				if child.err != nil {
					return nil, child.err
				}
				seq++
				child.seq = seq
				heap.Push(pq, child)
			}
			forced[r] = node.assignment[r]
		}
	}
	return out, nil
}

// murtyNode is a subproblem: the base matrix with some pairs forced and some
// forbidden, and its optimal assignment.
type murtyNode struct {
	forced     map[int]int // row → column
	forbidden  map[[2]int]bool
	assignment []int
	cost       float64
	seq        int
	err        error
}

// solve finds the node's optimum; it reports false if the subproblem is
// infeasible. Other errors are left in n.err.
func (n *murtyNode) solve(base [][]float64, rows, cols int) bool {
	c := make([][]float64, rows)
	for i := range c {
		c[i] = append([]float64(nil), base[i]...)
	}
	for p := range n.forbidden {
		c[p[0]][p[1]] = math.Inf(1)
	}
	for r, col := range n.forced {
		for j := 0; j < cols; j++ {
			if j != col {
				c[r][j] = math.Inf(1)
			}
		}
		for i := 0; i < rows; i++ {
			if i != r {
				c[i][col] = math.Inf(1)
			}
		}
	}
	a, total, err := Solve(c)
	if errors.Is(err, ErrInfeasible) {
		return false
	}
	if err != nil {
		n.err = err
		return true
	}
	n.assignment, n.cost = a, total
	return true
}

func copyForced(m map[int]int) map[int]int {
	out := make(map[int]int, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func copyForbidden(m map[[2]int]bool) map[[2]int]bool {
	out := make(map[[2]int]bool, len(m)+1)
	for k, v := range m {
		out[k] = v
	}
	return out
}

// orient converts an assignment of the working (possibly transposed) matrix
// back to the caller's rows.
func orient(a []int, transposed bool, n int) []int {
	if !transposed {
		return append([]int(nil), a...)
	}
	out := make([]int, n)
	for i := range out {
		out[i] = -1
	}
	for j, i := range a { // working row j is caller column j
		out[i] = j
	}
	return out
}

// murtyQueue is a min-heap on cost, ties broken by creation order.
type murtyQueue []*murtyNode

func (q murtyQueue) Len() int { return len(q) }
func (q murtyQueue) Less(i, j int) bool {
	if q[i].cost != q[j].cost {
		return q[i].cost < q[j].cost
	}
	return q[i].seq < q[j].seq
}
func (q murtyQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *murtyQueue) Push(x any)   { *q = append(*q, x.(*murtyNode)) }
func (q *murtyQueue) Pop() any {
	old := *q
	x := old[len(old)-1]
	*q = old[:len(old)-1]
	return x
}
