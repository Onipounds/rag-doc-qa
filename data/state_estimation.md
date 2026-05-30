# State Estimation and the Kalman Filter

State estimation is the problem of inferring the hidden internal state of a
system from noisy measurements. In industrial monitoring this often means
recovering a clean estimate of a quantity such as temperature, position, or
charge from sensor readings that are corrupted by noise.

The Kalman filter is the classic recursive estimator for linear systems with
Gaussian noise. It alternates between a predict step, which propagates the
estimate forward using a model of the system dynamics, and an update step,
which corrects the estimate using the latest measurement. The filter tracks not
only the estimate itself but also its uncertainty, expressed as a covariance.

The Extended Kalman Filter (EKF) generalises the Kalman filter to nonlinear
systems by linearising the system and measurement models at each step using
their Jacobians. The EKF is widely used in navigation, robotics, and target
tracking, where the relationship between the state and the measurements is not
linear.
