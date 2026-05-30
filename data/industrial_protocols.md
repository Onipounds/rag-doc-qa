# Industrial Protocols and Telemetry

Industrial equipment is often controlled by programmable logic controllers
(PLCs). To read data from a PLC, software speaks an industrial protocol. For
Siemens S7 controllers the S7 communication protocol is common, and open
libraries such as snap7 can read and write controller memory over the network.

Telemetry is the practice of collecting measurements from remote equipment and
transmitting them to a central system. A typical pipeline reads tags from
controllers, sends the readings to an ingestion service over HTTP, stores them
in a time-series database, and visualises them on a dashboard.

Operational technology (OT) security is concerned with protecting these
industrial systems. Because many industrial protocols were designed without
authentication, monitoring tools and network segmentation are important for
keeping control systems safe from tampering and from accidental faults.
