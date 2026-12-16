# Interrupted pilot · 16 December 2026

This was a 120-minute attempt starting at 05:54 UTC. The recorder stopped
partway through minute 6, before writing a manifest. The [original bytes](events.jsonl)
end after the traffic poll at 06:00:16.797 UTC. The reason is unknown.
**No score** from this attempt enters any comparison.

```sh
cargo xtask streams preview --capture docs/streams/pilot-2026-12-16/interrupted \
  --output target/pilot-prefix
```

The log contains 16 complete lines (SHA-256
`3ca7c17d6dda0593748bd187b7e78443ffb79af448c469aab78a76ff75ead9ac`).
The preview keeps the 14 polls through minute 5 (SHA-256
`ec4225111cd85f767d35c65b749a96f8febb4a6462a99e8eb660be922bdfc469`).
It accepted one weather reading, four traffic readings and six bike
readings. No learner completed twelve updates. The partial minute, missing
time and unanswered questions cannot be replaced with observations from a
later run. The [frozen study](../../replication.md) starts on 17 December.

Source: [NOAA CO-OPS; Fintraffic / digitraffic.fi (CC BY 4.0); Oslo City
Bike (NLOD 2.0)](../../README.md#source-credits-and-transformations).
The linked notes describe the sensors, selection and transformations.
