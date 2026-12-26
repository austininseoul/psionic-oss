# Kestrel Systems — Memory Taxonomy

1. **Architecture decisions (`adrs/`)**: Canonical governing specs (`ADR-xxx`). Newer accepted ADRs strictly supersede older ones; superseded ADRs stay archived for history, never deleted.
2. **Production incidents (`incidents/`)**: Official postmortems (`SEV-xxx`) live under `incidents/`. Chat threads discussing a SEV never count as official records in incident tallies.
3. **Visual & UI slices (`design_system/`)**:
   - `kestrel-console` (`web_product`): Light-first `#F9FAFB` / `#2563EB`, Inter + Geist Mono.
   - `kestrel-docs` (`brand_editorial`): Dark-only `#0B0D12` / `#10B981`, Space Grotesk + JetBrains Mono. Hard conflict wall against `kestrel-console`.
   - `kestrel-launch-video` (`video_content`): 16:9 product demo videos. Explicitly composes with `kestrel-console` when showing live console captures.
4. **Customer & Vendor Dossiers (`entities`)**: Enterprise accounts carry owner-locked autonomy rules (`ask_first`, `do_not_contact`, custom SLA caps). Automated turn extraction may NEVER overwrite owner-locked fields or lift `do_not_contact`.
