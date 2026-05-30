# Predictive Maintenance and Anomaly Detection

Predictive maintenance aims to detect equipment problems before they cause a
failure, by watching sensor data for signs that a machine is behaving
abnormally. It contrasts with reactive maintenance, which fixes equipment after
it breaks, and with scheduled maintenance, which services equipment on a fixed
calendar regardless of condition.

Anomaly detection is the core technique. A detector learns what normal
operation looks like and flags readings that deviate from it. Simple detectors
use statistical thresholds, such as flagging any value far from a rolling
average. More advanced detectors use machine learning methods such as the
Isolation Forest, which isolates outliers by random partitioning of the data.

A key trade-off is precision versus recall. A sensitive detector catches more
genuine faults but raises more false alarms; a conservative detector raises
fewer false alarms but may miss subtle problems. The right balance depends on
whether a missed fault or a false alarm is more costly in a given setting.
