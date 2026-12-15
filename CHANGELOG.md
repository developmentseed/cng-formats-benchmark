# Changelog

## [0.10.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.9.0...v0.10.0) (2026-12-15)


### Features

* add HAWK streaming GeoParquet conversion and query trials ([#137](https://github.com/developmentseed/cng-formats-benchmark/issues/137)) ([1ac6362](https://github.com/developmentseed/cng-formats-benchmark/commit/1ac6362f959c008b5749c56f2ad638fc3031e363))

## [0.9.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.8.0...v0.9.0) (2026-09-03)


### Features

* **co3d:** add a `co3d-cars` reader (CARS tiled LAZ) and the CO3D -&gt; COPC arm ([#89](https://github.com/developmentseed/cng-formats-benchmark/issues/89)) ([b1835b5](https://github.com/developmentseed/cng-formats-benchmark/commit/b1835b5dc16a9e407c046e76b4ba60087da918e9))


### Bug Fixes

* **copc:** build the octree on consistent metric units, sample every node, and make the LOD figure honest ([#135](https://github.com/developmentseed/cng-formats-benchmark/issues/135)) ([22f76ba](https://github.com/developmentseed/cng-formats-benchmark/commit/22f76ba8e69a37281f4522399b894716938060ad))
* **copc:** skip a legitimately empty tile instead of aborting the batch ([#133](https://github.com/developmentseed/cng-formats-benchmark/issues/133)) ([e2e3e82](https://github.com/developmentseed/cng-formats-benchmark/commit/e2e3e825f2bf038b40bc50e9a48de95cf808dc28))

## [0.8.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.7.1...v0.8.0) (2026-08-14)


### Features

* **display:** pan-and-zoom session, drop repeated-tile sampling ([#124](https://github.com/developmentseed/cng-formats-benchmark/issues/124)) ([ebce3f3](https://github.com/developmentseed/cng-formats-benchmark/commit/ebce3f3998777340e2cf20134ba6f7ec94160c03))
* **formats:** bundle multi-component writes for GeoZarr store, COG multi-band ([#103](https://github.com/developmentseed/cng-formats-benchmark/issues/103)) ([7079bc6](https://github.com/developmentseed/cng-formats-benchmark/commit/7079bc61e4013bed590cd76de2666b595a4e2bdd))
* **geozarr:** add shard_shape/chunk_shape: auto to stop silent shard fragmentation ([#113](https://github.com/developmentseed/cng-formats-benchmark/issues/113)) ([399b652](https://github.com/developmentseed/cng-formats-benchmark/commit/399b65233011bac0b80173b91b96cb26aea408d3))
* **geozarr:** bundle S1 RTC VV+VH on the cross-mission resolution ladder ([#110](https://github.com/developmentseed/cng-formats-benchmark/issues/110)) ([6e382fe](https://github.com/developmentseed/cng-formats-benchmark/commit/6e382fee8ed32f361f17f6d2753608948576087f))


### Bug Fixes

* **display:** make /cog, /zarr, /geozarr display latency pan/zoom-comparable ([#117](https://github.com/developmentseed/cng-formats-benchmark/issues/117)) ([27fc869](https://github.com/developmentseed/cng-formats-benchmark/commit/27fc869146ad6eed99254d7f05269c046bb82f56))
* **display:** send explicit tilesize, bump titiler.eopf to v0.10.1 ([#131](https://github.com/developmentseed/cng-formats-benchmark/issues/131)) ([a162e9b](https://github.com/developmentseed/cng-formats-benchmark/commit/a162e9bff878f5519fc01ab5a82c1297ae2fa13a))
* **geozarr:** anchor S2/MAJA GeoZarr pyramids on native resolution groups ([#109](https://github.com/developmentseed/cng-formats-benchmark/issues/109)) ([ca528f6](https://github.com/developmentseed/cng-formats-benchmark/commit/ca528f673efa328e7fd7d1602b1f387d2170de6c))
* **geozarr:** consolidate metadata after every store write ([#127](https://github.com/developmentseed/cng-formats-benchmark/issues/127)) ([cc28aaa](https://github.com/developmentseed/cng-formats-benchmark/commit/cc28aaa60d39c11ef947794538abe5ee89ba9504))
* **geozarr:** flatten multiscale_levels:0 bundles and fix stock/geozarr display queries ([#123](https://github.com/developmentseed/cng-formats-benchmark/issues/123)) ([1381c67](https://github.com/developmentseed/cng-formats-benchmark/commit/1381c677a27821a558778df30550982021e5246a))
* **geozarr:** stop a bundled flat store's later components wiping grid attrs ([#106](https://github.com/developmentseed/cng-formats-benchmark/issues/106)) ([3587c37](https://github.com/developmentseed/cng-formats-benchmark/commit/3587c37472250114dcea11eac7de1918c8095bde))
* **geozarr:** unify the multi-resolution pyramid so every component gets a full chain ([#114](https://github.com/developmentseed/cng-formats-benchmark/issues/114)) ([751fbf5](https://github.com/developmentseed/cng-formats-benchmark/commit/751fbf5acf4945d96bcce40f69e2693d57aaa076))

## [0.7.1](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.7.0...v0.7.1) (2026-08-10)


### Bug Fixes

* **flatgeobuf:** fail fast on NULL geometries, add drop/point_from/sentinel policies ([#99](https://github.com/developmentseed/cng-formats-benchmark/issues/99)) ([a3bc063](https://github.com/developmentseed/cng-formats-benchmark/commit/a3bc063d8d64b056fea5b74b00c9d2976f37d00b))

## [0.7.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.6.0...v0.7.0) (2026-08-10)


### Features

* **cog:** make the COG codec configurable for a matched-codec comparison ([#79](https://github.com/developmentseed/cng-formats-benchmark/issues/79)) ([6bdbd93](https://github.com/developmentseed/cng-formats-benchmark/commit/6bdbd9398c7b74bfdd9d71651cce64870c32585b))
* **deploy:** wire Helm/compose to the bench tiler image ([#94](https://github.com/developmentseed/cng-formats-benchmark/issues/94)) ([aa2dac4](https://github.com/developmentseed/cng-formats-benchmark/commit/aa2dac45d3f246a837845723fe63ac47b39c8210))
* **flatgeobuf:** add a FlatGeobuf writer and a LakeSP FlatGeobuf arm ([#90](https://github.com/developmentseed/cng-formats-benchmark/issues/90)) ([1be803e](https://github.com/developmentseed/cng-formats-benchmark/commit/1be803ea9b9ad3b521e791f257ced835de9486d4))
* **geoparquet:** codec-sweep example arms and finer compression levers ([#80](https://github.com/developmentseed/cng-formats-benchmark/issues/80)) ([329250c](https://github.com/developmentseed/cng-formats-benchmark/commit/329250c0feb9b9ec7742fe4b3093f9535900d5a3))
* **geozarr:** build a multiscale pyramid by default, described by the Zarr conventions ([#78](https://github.com/developmentseed/cng-formats-benchmark/issues/78)) ([ed5122b](https://github.com/developmentseed/cng-formats-benchmark/commit/ed5122b1696761f68281bbe4f76629aaae0cdc96))
* **geozarr:** encode a packed source's scale with the scale_offset codec ([#77](https://github.com/developmentseed/cng-formats-benchmark/issues/77)) ([664f37e](https://github.com/developmentseed/cng-formats-benchmark/commit/664f37e75f04653c35fd1f95722a420a9b79bfe2))
* **harness:** route GeoZarr display through /geozarr, record the reader ([#95](https://github.com/developmentseed/cng-formats-benchmark/issues/95)) ([6dbbd80](https://github.com/developmentseed/cng-formats-benchmark/commit/6dbbd80e4567385adbe3e790d090688df43276ba))
* **runner:** add a run protocol (replicates, cold/warm cache, concurrency) ([#97](https://github.com/developmentseed/cng-formats-benchmark/issues/97)) ([b2d5ace](https://github.com/developmentseed/cng-formats-benchmark/commit/b2d5ace107a01de6b4353a92748fce2e76da9e46))
* **sentinel2:** add a sentinel2-l2b-snow-lis reader and small-file arm configs ([#91](https://github.com/developmentseed/cng-formats-benchmark/issues/91)) ([ae6ab20](https://github.com/developmentseed/cng-formats-benchmark/commit/ae6ab20bec02f54e41c09f3300b5aa20c3ca7fe7))
* **swot:** content-complete all-variable arm + France-filtered product set ([#92](https://github.com/developmentseed/cng-formats-benchmark/issues/92)) ([d976d3a](https://github.com/developmentseed/cng-formats-benchmark/commit/d976d3ab63e9595b9528e2f65ace79f3038c7334))
* **tiler:** bench TiTiler app with GeoZarrReader-backed /geozarr router ([#93](https://github.com/developmentseed/cng-formats-benchmark/issues/93)) ([6ddeba7](https://github.com/developmentseed/cng-formats-benchmark/commit/6ddeba7eb89f67ea258ca24673ec19d4cf64efaf))


### Bug Fixes

* **read:** random subset-read sampling + spread metric ([#81](https://github.com/developmentseed/cng-formats-benchmark/issues/81)) ([fc8f7aa](https://github.com/developmentseed/cng-formats-benchmark/commit/fc8f7aa54130d19060607ef215154188ca25bcae))
* **sentinel2:** propagate MAJA nodata and reflectance scale to both outputs ([#75](https://github.com/developmentseed/cng-formats-benchmark/issues/75)) ([c179010](https://github.com/developmentseed/cng-formats-benchmark/commit/c17901093f4a520be46a08b6274fa983d9276ad0))

## [0.6.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.5.0...v0.6.0) (2026-06-30)


### Features

* **deploy:** drop titiler-xarray in favour of TiTiler 2.0+ /zarr endpoint ([#62](https://github.com/developmentseed/cng-formats-benchmark/issues/62)) ([ad8159e](https://github.com/developmentseed/cng-formats-benchmark/commit/ad8159e884fb23f08257a9419407f3a1656d96e1))
* **deploy:** tune TiTiler GDAL caching and uvicorn workers for display metric ([#61](https://github.com/developmentseed/cng-formats-benchmark/issues/61)) ([bd12d78](https://github.com/developmentseed/cng-formats-benchmark/commit/bd12d78b34ee2310d06a57ec4cb0cbfe5d91549a))
* **vrt:** single-band viewer VRTs for scalar datasets ([#68](https://github.com/developmentseed/cng-formats-benchmark/issues/68)) ([cb46390](https://github.com/developmentseed/cng-formats-benchmark/commit/cb46390cb72be45b47dbde61e510d6970c6e9b6d))


### Bug Fixes

* **deploy:** scope the titiler Service/Deployment selector by release ([#65](https://github.com/developmentseed/cng-formats-benchmark/issues/65)) ([e7b4b6d](https://github.com/developmentseed/cng-formats-benchmark/commit/e7b4b6d701511d31f220e0cd851776106586637b))
* **runner:** make per-product read/display metrics best-effort ([#64](https://github.com/developmentseed/cng-formats-benchmark/issues/64)) ([735b477](https://github.com/developmentseed/cng-formats-benchmark/commit/735b47724350d8dfe8b96c9690726f9e619152a4))
* **storage:** avoid broad S3 scan for multi-tile alternation patterns ([#59](https://github.com/developmentseed/cng-formats-benchmark/issues/59)) ([6efb57c](https://github.com/developmentseed/cng-formats-benchmark/commit/6efb57c7dfd765371937fd854cdcbfcacb41b829))

## [0.5.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.4.0...v0.5.0) (2026-06-29)


### Features

* **datasets:** regex product filter to select a multi-tile AOI in one run ([#50](https://github.com/developmentseed/cng-formats-benchmark/issues/50)) ([0b18795](https://github.com/developmentseed/cng-formats-benchmark/commit/0b18795a3205c3c405a87807a1d30a1d10d55e2e))
* **models:** uniform codec and compression_ratio across all ObjectLayout kinds ([#57](https://github.com/developmentseed/cng-formats-benchmark/issues/57)) ([603ccd3](https://github.com/developmentseed/cng-formats-benchmark/commit/603ccd37e922f890d8f73d678f54b59e986ff46a))
* RGB composite VRTs for manual TiTiler inspection ([#45](https://github.com/developmentseed/cng-formats-benchmark/issues/45)) ([1812af9](https://github.com/developmentseed/cng-formats-benchmark/commit/1812af91079412b28475879cc22e88dec7459339))
* **runner:** timestamped progress logging to stderr ([#51](https://github.com/developmentseed/cng-formats-benchmark/issues/51)) ([5029453](https://github.com/developmentseed/cng-formats-benchmark/commit/5029453a9684f5a4a6b26293c318ac6cfe652783))


### Bug Fixes

* **metrics:** bytes_in for zip-delivered sources (closes [#47](https://github.com/developmentseed/cng-formats-benchmark/issues/47)) ([#48](https://github.com/developmentseed/cng-formats-benchmark/issues/48)) ([084b1f2](https://github.com/developmentseed/cng-formats-benchmark/commit/084b1f2f44a902a09cea77592fef3e52a37f5b06))
* **vrt:** emit OverviewList and always set NoDataValue; fix COG nodata param ([#53](https://github.com/developmentseed/cng-formats-benchmark/issues/53)) ([3def77b](https://github.com/developmentseed/cng-formats-benchmark/commit/3def77b1ebde0f9a5c03a69edd95412af9afbf47))

## [0.4.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.3.0...v0.4.0) (2026-06-25)


### Features

* **copc:** carry the full PIXC pixel_cloud variable set (content-complete COPC) ([#38](https://github.com/developmentseed/cng-formats-benchmark/issues/38)) ([0c3b11d](https://github.com/developmentseed/cng-formats-benchmark/commit/0c3b11db0c81d759793590cd0c7555e5bb689b69))
* **copc:** publish the octree level-of-detail figure as a systematic run output ([#44](https://github.com/developmentseed/cng-formats-benchmark/issues/44)) ([335fa85](https://github.com/developmentseed/cng-formats-benchmark/commit/335fa85a86c5c512a169ae0fe6a1db404b79adec))
* **metrics:** source size (bytes_in) for the PIXC arm + COPC compression ratio ([#43](https://github.com/developmentseed/cng-formats-benchmark/issues/43)) ([7e6b2b9](https://github.com/developmentseed/cng-formats-benchmark/commit/7e6b2b97bcb39684f4ad1532ad1c07843fe99c02))
* swot-lakesp-prior vector reader + GeoParquet adapter (LakeSP -&gt; GeoParquet) ([#31](https://github.com/developmentseed/cng-formats-benchmark/issues/31)) ([3d2dc32](https://github.com/developmentseed/cng-formats-benchmark/commit/3d2dc327bb20b458a010efe7d15f5acfedfd85d7))
* swot-pixc point-cloud reader + COPC adapter (PIXC -&gt; COPC) ([#34](https://github.com/developmentseed/cng-formats-benchmark/issues/34)) ([5b179b1](https://github.com/developmentseed/cng-formats-benchmark/commit/5b179b1c1d6ee20baa8e853be2e5e0a5d35d919a))
* swot-raster100m netCDF-raster reader (GranuleDataset -&gt; GeoZarr) ([#29](https://github.com/developmentseed/cng-formats-benchmark/issues/29)) ([b2af313](https://github.com/developmentseed/cng-formats-benchmark/commit/b2af313c7475b96439ab79035acf566c259322d1))


### Bug Fixes

* **copc:** bound octree node size by the per-node budget (no giant leaf) ([#42](https://github.com/developmentseed/cng-formats-benchmark/issues/42)) ([da78818](https://github.com/developmentseed/cng-formats-benchmark/commit/da7881858e3fb5d826f724d680f500af5aa51c49))
* **copc:** download the PIXC granule with boto3, not s3fs (read-timeout) ([#40](https://github.com/developmentseed/cng-formats-benchmark/issues/40)) ([96ed02d](https://github.com/developmentseed/cng-formats-benchmark/commit/96ed02de1580804034d369d5889f78f235f82b71))
* **copc:** read the PIXC source granule in one GET, not HDF5-over-s3fs random access ([#39](https://github.com/developmentseed/cng-formats-benchmark/issues/39)) ([6712fe8](https://github.com/developmentseed/cng-formats-benchmark/commit/6712fe88bd26b0f03e50e59230e149bbc8b2d1b7))
* default display_titiler_path to "" for GeoZarr display ([#30](https://github.com/developmentseed/cng-formats-benchmark/issues/30)) ([1354c72](https://github.com/developmentseed/cng-formats-benchmark/commit/1354c72e88c460692bf999837ee36fd46068fcdb))
* gdal_session overlays os.environ for non-rasterio GDAL bindings (pyogrio) ([#32](https://github.com/developmentseed/cng-formats-benchmark/issues/32)) ([64a232d](https://github.com/developmentseed/cng-formats-benchmark/commit/64a232dc00f26f7dc1941e7401fa70698411d07f))
* route the runner to titiler-xarray for GeoZarr display ([#23](https://github.com/developmentseed/cng-formats-benchmark/issues/23)) ([3293dfd](https://github.com/developmentseed/cng-formats-benchmark/commit/3293dfddea66cbe393f1c7446b5efcabf5d17ff9))


### Performance Improvements

* **copc:** cut content-complete build peak memory (free source arrays) ([#41](https://github.com/developmentseed/cng-formats-benchmark/issues/41)) ([2729764](https://github.com/developmentseed/cng-formats-benchmark/commit/27297641689bd831dba2a46034846e0325e4e3e9))

## [0.3.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.2.0...v0.3.0) (2026-06-23)


### Features

* Add sentinel1 RTC reader (S1Tiling/OTB gamma0 VV/VH bands) ([ffc4e88](https://github.com/developmentseed/cng-formats-benchmark/commit/ffc4e88250d47d7236c1473420ddf5e8bb211297))
* GeoZarr v3 (2D, per-component) adapter + per-format layout describer ([ed80143](https://github.com/developmentseed/cng-formats-benchmark/commit/ed80143a80a93b0f85baa1b8932ee3bda1a51f84))
* M2.5: GeoZarr v3 (2D, per-component) adapter + per-format layout describer ([0d4eed5](https://github.com/developmentseed/cng-formats-benchmark/commit/0d4eed52770bc297c869a68d38bbf0510ca18540))
* sentinel1 RTC reader (S1Tiling/OTB gamma0 VV/VH bands) ([015bdca](https://github.com/developmentseed/cng-formats-benchmark/commit/015bdca5bd6e0fe099afd99197d93b020d2fd2e2))


### Bug Fixes

* address Copilot review on the GeoZarr PR ([5097282](https://github.com/developmentseed/cng-formats-benchmark/commit/5097282fbea851d1109c913c5ddd6c96ae777c63))
* address second Copilot review pass on the GeoZarr PR ([117d56d](https://github.com/developmentseed/cng-formats-benchmark/commit/117d56d3a76e348f166671c728e19011e50b937a))
* address third Copilot review pass on the GeoZarr PR ([3096f52](https://github.com/developmentseed/cng-formats-benchmark/commit/3096f5239e40cacb53358e90ba169f8f1c8a4c55))

## [0.2.0](https://github.com/developmentseed/cng-formats-benchmark/compare/v0.1.0...v0.2.0) (2026-06-18)


### Features

* capture each object's tiling layout in the result ([bea4d07](https://github.com/developmentseed/cng-formats-benchmark/commit/bea4d07f1597b0b18facead31a876fd0226a2592))
* capture each object's tiling layout in the result ([a662584](https://github.com/developmentseed/cng-formats-benchmark/commit/a662584be10edc88bd8ef8089d51b6ed54c6321c))
* layout-aware datasets — multi-component products + roll-up ([39bb6c3](https://github.com/developmentseed/cng-formats-benchmark/commit/39bb6c34d87ce0bb0438012f3c727400a48cde9f))


### Bug Fixes

* _S3SeekableReader.close() so zip-delivery datasets work over S3 ([f717169](https://github.com/developmentseed/cng-formats-benchmark/commit/f71716988dcaa8b9916dca0ddf683817f02c48b2))
* _S3SeekableReader.close() so zip-delivery datasets work over S3 ([7efb862](https://github.com/developmentseed/cng-formats-benchmark/commit/7efb862e78bb55e815ff13e60614221b2dbf4739))
* bound dataset enumeration server-side and sample a representative band ([6edb0eb](https://github.com/developmentseed/cng-formats-benchmark/commit/6edb0ebcaaf848cb5e3f4e166369b01432039915))
* bound dataset enumeration server-side and sample a representative band ([eb53001](https://github.com/developmentseed/cng-formats-benchmark/commit/eb5300159fd908bf45bbc3e45204a0922454a638))

## 0.1.0 (2026-06-18)


### Features

* chunk-aware display benchmark with tile/chunk layout image ([1c593c0](https://github.com/developmentseed/cng-formats-benchmark/commit/1c593c04b654f7d5f10e02e0a478da59d499bdd9))
* chunk-aware display benchmark with tile/chunk layout image ([bb92050](https://github.com/developmentseed/cng-formats-benchmark/commit/bb92050d43568097cc3a9191102e37196c78458b))
* support nodeSelector; stop blocking archive sources over /vsis3 ([4d5f9f7](https://github.com/developmentseed/cng-formats-benchmark/commit/4d5f9f794cf546012237f5f04eb322f1e1f423c9))


### Bug Fixes

* **helm:** gate the runner Job on TiTiler readiness ([2db57ed](https://github.com/developmentseed/cng-formats-benchmark/commit/2db57edfdd7dfdc2ddaa5346dfa8cf22d81b137a))


### Documentation

* MkDocs site (architecture + getting started + reference) and consolidated README ([a065a78](https://github.com/developmentseed/cng-formats-benchmark/commit/a065a78011ebd5b6b9e5a384c7fb66ca84ed7253))
* MkDocs site (architecture + getting started + reference) and consolidated README ([e7146aa](https://github.com/developmentseed/cng-formats-benchmark/commit/e7146aac22e0c1494f48a086d6990929c364a245))
