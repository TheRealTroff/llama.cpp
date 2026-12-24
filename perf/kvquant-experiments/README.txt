2026-08-27: the cold capture/replay archives were compressed to per-set tarballs
(zstd --ultra -22; each verified before its original was deleted):

  traces/aug23.tar.zst                    - 10 replayed captures incl. w1-w5 replays
  traces/aug23-skinny.tar.zst             - matched-width skinny captures + plain replays
  traces/aug25-m4-width4-profile.tar.zst
  profiles/aug25-w7-width-economy.tar.zst - the _di w7 captures (metal-repack-inplace build)
  profiles/aug25-sumy-fold.tar.zst        - r2-sumy raw = shaderprof-table validation bundle
  profiles/aug25-m4-width4-profile.tar.zst
  profiles/aug25-m4-width4-latency.tar.zst

Unpack with: zstd -d --stdout <set>.tar.zst | tar -xf -   (decompression is fast)

Still uncompressed: profiles/aug25-skinny-probes (live validation bundle for
perf/shaderprof-table.py), profiles/aug27-skinny-di-pair (plain-vs-_di captures),
profiles/shaderprof-decoded/ (per-instruction decode JSONs for EVERYTHING above -
check here before unpacking anything; llama.cpp-prod/perf/instruction-economy-league.md
is the summary).
