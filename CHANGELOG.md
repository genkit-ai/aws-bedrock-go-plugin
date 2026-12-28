# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.22.11](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.10...v1.22.11) (2026-12-28)

### ⚙️ Continuous Integration

* **deps:** bump golangci/golangci-lint-action from 9.3.0 to 10.0.0 ([#283](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/283)) ([a561ff5](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/a561ff5c78bba5edc3b9f1c497b07fba6909569c))

## [1.22.10](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.9...v1.22.10) (2026-12-07)

### ⚙️ Continuous Integration

* **deps-dev:** bump cross-spawn from 7.0.6 to 7.1.2 ([#271](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/271)) ([1d5e003](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/1d5e0034895ae9af9bfbb4f19b0747612c6c3762))

## [1.22.9](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.8...v1.22.9) (2026-12-07)

### ⚙️ Continuous Integration

* **deps:** bump actions/setup-node from 7.1.0 to 7.2.0 ([#266](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/266)) ([ef131ae](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/ef131aee8d71709a575738b14b33321d3e630200))

## [1.22.8](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.7...v1.22.8) (2026-11-23)

### ⚙️ Continuous Integration

* **deps:** bump actions/setup-go from 7.0.0 to 7.1.0 ([#257](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/257)) ([8ba10ee](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/8ba10ee721e4853fed93dbc4efd4faec999f2122))

## [1.22.7](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.6...v1.22.7) (2026-11-16)

### ⚙️ Continuous Integration

* run workflows on go 1.26 and pin actions ([#256](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/256)) ([0f2e51e](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/0f2e51ea5f50b80da2466e781794c187ca7e4163))

## [1.22.6](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.5...v1.22.6) (2026-11-09)

### 🐛 Bug Fixes

* **deps:** patch vulnerable transitive npm dependencies ([#248](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/248)) ([2290536](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/22905365e070fa18bcb3172095df63a63243edc0))

## [1.22.5](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.4...v1.22.5) (2026-08-15)

### 🐛 Bug Fixes

* strip unknown keys from image generation config before sending to Bedrock ([#191](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/191)) ([2797ea9](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/2797ea9b46553f0bcabaf78adb3eee74ff3d06a6))

## [1.22.4](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.3...v1.22.4) (2026-07-20)

### ⚙️ Continuous Integration

* **deps:** bump actions/setup-go from 6 to 7 ([#168](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/168)) ([5ea4a5f](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/5ea4a5fe518a23d1aea69bacbdb347799dc05cb2))
* **deps:** bump actions/setup-node from 6 to 7 ([#169](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/169)) ([dd40eb1](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/dd40eb1440c40d8d908aa6cafb3efd081e9ca5bd))

## [1.22.3](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.2...v1.22.3) (2026-07-13)

### 🐛 Bug Fixes

* **test, doc:** opt in live test matrix and refresh documentation ([#167](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/167)) ([4158c7e](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/4158c7e43bdc0d613272ffb0bbaa3312f06c0fdc))

## [1.22.2](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.1...v1.22.2) (2026-07-13)

### 🚨 Tests

* **bedrock:** expand unit and live test coverage ([#166](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/166)) ([b625388](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/b6253881114cca15c59bc2e10130c13da15ac7cb))

## [1.22.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.22.0...v1.22.1) (2026-07-07)

### 🐛 Bug Fixes

* **bedrock:** resolve AWS region via SDK config chain ([#162](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/162)) ([2789648](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/2789648eba1f9927e7b0c98a62a93de80eb7d1ea))

## [1.22.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.21.0...v1.22.0) (2026-07-07)

### 🚀 Features

* **image:** image generation across more families ([#161](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/161)) ([bfe8ee1](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/bfe8ee103427f3e5813f9e4e286047e769b168e2))

## [1.21.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.20.1...v1.21.0) (2026-07-06)

### 🚀 Features

* **bedrock:** implement Bedrock model capability registry defaults ([#160](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/160)) ([25ff9d6](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/25ff9d6158d92dd86b0d73262f853265c15aa2ec))

## [1.20.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.20.0...v1.20.1) (2026-06-30)

### 📦 Code Refactoring

* **stream:** reassemble streamed content by block index ([#155](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/155)) ([e28eb35](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/e28eb35874417516e786f86e662131488faed93a))

## [1.20.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.19.1...v1.20.0) (2026-06-29)

### 🚀 Features

* **generate:** improve Converse request/response conversion ([#154](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/154)) ([6a9f8b3](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/6a9f8b3b963cbfa5c808a327f812416921078896))

## [1.19.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.19.0...v1.19.1) (2026-06-29)

### ⚙️ Continuous Integration

* **deps:** bump actions/cache from 5 to 6 ([#150](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/150)) ([375c0dc](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/375c0dccd8d1ec2863ec26dbc77ee9882fae8c0e))

## [1.19.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.18.0...v1.19.0) (2026-06-29)

### 🚀 Features

* **generate:** improve Converse request/response conversion ([#153](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/153)) ([2aae110](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/2aae110950254fdf14f4d9b9dd0b98ef57c52602))

## [1.18.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.17.0...v1.18.0) (2026-06-24)

### 🚀 Features

* **generate:** support richer per call config surface ([#149](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/149)) ([629980e](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/629980e87887c983e238d5fcbcbed91f3db51959))

## [1.17.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.16.1...v1.17.0) (2026-06-24)

### 🚀 Features

* **embed:** extend embeddings to all Bedrock model families ([#148](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/148)) ([9391bf6](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/9391bf625ac2664bd7d65f010f01005beb409ee8))

## [1.16.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.16.0...v1.16.1) (2026-06-22)

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 6 to 7 ([#145](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/145)) ([0715d4d](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/0715d4da21e854ba2537caa12c9401cb257c7f7e))

## [1.16.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.15.0...v1.16.0) (2026-06-19)

### 🚀 Features

* add Bedrock reasoning support ([#142](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/142)) ([8dc3b57](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/8dc3b5747ea09defa31d347da260834cdcecb293))

## [1.15.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.14.1...v1.15.0) (2026-06-19)

### 🚀 Features

* **rerank:** add Bedrock reranking support ([#141](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/141)) ([febe9b6](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/febe9b6ac38b365535f32341aa02fceb67a25346))

## [1.14.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.14.0...v1.14.1) (2026-06-18)

### 📦 Code Refactoring

* **bedrock:** split bedrock plugin implementation by concern ([#140](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/140)) ([b865103](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/b865103cd051454ae119d59cb405a8533f11c83a))

## [1.14.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.13.0...v1.14.0) (2026-05-04)

### 🚀 Features

* bump versions ([4b7f165](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/4b7f165a89ea29506e408940bed93323aaa9807a))

## [1.13.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.12.1...v1.13.0) (2026-04-06)

### 🚀 Features

* **media:** add Word, Excel, and CSV document format support ([#112](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/112)) ([2e219fa](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/2e219fab6fc3b00f92c0070f3d918fba9c2bfbd3))

## [1.12.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.12.0...v1.12.1) (2026-04-06)

### 🐛 Bug Fixes

* route PDF/doc media to DocumentBlock ([#111](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/111)) ([81b8593](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/81b859356853a40107c205d62426f64b231daf46))

## [1.12.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.11.1...v1.12.0) (2026-04-06)

### 🚀 Features

* bump versions ([648286e](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/648286e3c726e02fa8aef7beddcaf365819c1bff))
* bump versions ([#110](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/110)) ([66a11e9](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/66a11e97c7c406a09bd2945e7defdade0dc482d9))

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 4 to 6 ([#80](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/80)) ([3e1806f](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/3e1806f7531994a506388d7f9b289ab0d1cac377))
* **deps:** bump goreleaser/goreleaser-action from 6 to 7 ([#83](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/83)) ([e77c60f](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/e77c60f68db37d710c776062aa9288e504c3c6b2))

## [1.11.1](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.11.0...v1.11.1) (2026-01-27)

### 🐛 Bug Fixes

* release ([d1f9901](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/d1f99019894ff3fa716cf42d2c818b4877037145))

## [1.11.0](https://github.com/genkit-ai/aws-bedrock-go-plugin/compare/v1.10.5...v1.11.0) (2026-01-26)

### 🚀 Features

* **models:** Support calling models via cross-region inference profiles. ([#67](https://github.com/genkit-ai/aws-bedrock-go-plugin/issues/67)) ([20eab2a](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/20eab2a201609d47e8ba33ca470abbbd4e48409c))

### 🐛 Bug Fixes

* release ([c2770a6](https://github.com/genkit-ai/aws-bedrock-go-plugin/commit/c2770a60330cd1e329cd78444b164271de6a1cd4))

## [1.10.5](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.10.4...v1.10.5) (2025-12-15)

### ⚙️ Continuous Integration

* **deps:** bump actions/cache from 4 to 5 ([#61](https://github.com/xavidop/genkit-aws-bedrock-go/issues/61)) ([54ebb99](https://github.com/xavidop/genkit-aws-bedrock-go/commit/54ebb994758f13b3760c104ff695393694c53d39))

## [1.10.4](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.10.3...v1.10.4) (2025-12-08)

### 🐛 Bug Fixes

* bump github.com/aws/aws-sdk-go-v2/config ([#57](https://github.com/xavidop/genkit-aws-bedrock-go/issues/57)) ([ab69a90](https://github.com/xavidop/genkit-aws-bedrock-go/commit/ab69a90a29a822e0a73fa6add9da61378e8eec66))

## [1.10.3](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.10.2...v1.10.3) (2025-12-08)

### ⚙️ Continuous Integration

* **deps:** bump github/codeql-action from 3 to 4 ([#56](https://github.com/xavidop/genkit-aws-bedrock-go/issues/56)) ([8838ee2](https://github.com/xavidop/genkit-aws-bedrock-go/commit/8838ee2fa1f5143df60a4e4ede1c5a52a946fc07))

## [1.10.2](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.10.1...v1.10.2) (2025-12-08)

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 4 to 6 ([#55](https://github.com/xavidop/genkit-aws-bedrock-go/issues/55)) ([6c5a253](https://github.com/xavidop/genkit-aws-bedrock-go/commit/6c5a2538b856a905acf486cf2717dea073cb47ae))

## [1.10.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.10.0...v1.10.1) (2025-12-02)

### 🐛 Bug Fixes

* remove firebase from the docs ([b0a09ec](https://github.com/xavidop/genkit-aws-bedrock-go/commit/b0a09ec4ceda810d8b40e787a7adefc6679f9100))

## [1.10.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.9.1...v1.10.0) (2025-11-29)

### 🚀 Features

* bump version ([ad5f1c9](https://github.com/xavidop/genkit-aws-bedrock-go/commit/ad5f1c9068e4eac758927dada12fd2f7b211dee8))
* bump versions ([52bdfd9](https://github.com/xavidop/genkit-aws-bedrock-go/commit/52bdfd9e2593e09f22a272f64628b845f5f9076e))

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 5 to 6 ([#50](https://github.com/xavidop/genkit-aws-bedrock-go/issues/50)) ([a99cd72](https://github.com/xavidop/genkit-aws-bedrock-go/commit/a99cd720dd334e893f826f3a97a8223336cac38d))

## [1.9.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.9.0...v1.9.1) (2025-11-10)

### ⚙️ Continuous Integration

* **deps:** bump golangci/golangci-lint-action from 8 to 9 ([#45](https://github.com/xavidop/genkit-aws-bedrock-go/issues/45)) ([87f500e](https://github.com/xavidop/genkit-aws-bedrock-go/commit/87f500eb3d13ca7807c8b72d18156d898f3562de))

## [1.9.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.8.1...v1.9.0) (2025-11-10)

### 🚀 Features

* bump deps ([bdfaea5](https://github.com/xavidop/genkit-aws-bedrock-go/commit/bdfaea500d5d84e9426f989978222a281da5eef2))

## [1.8.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.8.0...v1.8.1) (2025-10-20)

### ⚙️ Continuous Integration

* **deps:** bump actions/setup-node from 5 to 6 ([#35](https://github.com/xavidop/genkit-aws-bedrock-go/issues/35)) ([314b051](https://github.com/xavidop/genkit-aws-bedrock-go/commit/314b05123ca1e343379ec79c9ad2973ec6ed074a))

## [1.8.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.7.0...v1.8.0) (2025-10-11)

### 🚀 Features

* add support for cache points ([#31](https://github.com/xavidop/genkit-aws-bedrock-go/issues/31)) ([c022571](https://github.com/xavidop/genkit-aws-bedrock-go/commit/c022571a1ec3e305a0a0db3b97f35b4bc13c3e3d))

## [1.7.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.6.0...v1.7.0) (2025-09-22)

### 🚀 Features

* bump github.com/firebase/genkit/go from 1.0.2 to 1.0.4 ([#23](https://github.com/xavidop/genkit-aws-bedrock-go/issues/23)) ([64600bb](https://github.com/xavidop/genkit-aws-bedrock-go/commit/64600bb531ec8f013fb15d890656e6a827e0ec7e))

## [1.6.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.5.0...v1.6.0) (2025-09-15)

### 🚀 Features

* update versions ([0aacd79](https://github.com/xavidop/genkit-aws-bedrock-go/commit/0aacd794de59613a1b2f5134a181b00d4ca6eeca))

## [1.5.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.4.0...v1.5.0) (2025-09-10)

### 🚀 Features

* support for go 1.0.0 ([0ba3a54](https://github.com/xavidop/genkit-aws-bedrock-go/commit/0ba3a54c35663061f6307d6383ffebe5fb38b361))

## [1.4.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.3.1...v1.4.0) (2025-09-08)

### 🚀 Features

* update libs ([30c6498](https://github.com/xavidop/genkit-aws-bedrock-go/commit/30c64980445b6f9aa07bc5b522b4a1dd9d165f6a))

## [1.3.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.3.0...v1.3.1) (2025-08-29)

### 🐛 Bug Fixes

* docs ([9bb8ac4](https://github.com/xavidop/genkit-aws-bedrock-go/commit/9bb8ac4fb15b91754963025d88d81f676d235085))

## [1.3.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.2.1...v1.3.0) (2025-08-29)

### 🚀 Features

* update to genkit 0.7.0 ([6aa6ba2](https://github.com/xavidop/genkit-aws-bedrock-go/commit/6aa6ba22f3205a359efdd9061219898d7b45e37a))

## [1.2.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.2.0...v1.2.1) (2025-08-18)

### ⚙️ Continuous Integration

* **deps:** bump actions/checkout from 4 to 5 ([#7](https://github.com/xavidop/genkit-aws-bedrock-go/issues/7)) ([5f5dffb](https://github.com/xavidop/genkit-aws-bedrock-go/commit/5f5dffb078ae83f1ae064053d769d73497bfb940))

## [1.2.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.1.1...v1.2.0) (2025-08-11)

### 🚀 Features

* bump github.com/aws/aws-sdk-go-v2/service/bedrockruntime ([#6](https://github.com/xavidop/genkit-aws-bedrock-go/issues/6)) ([0fa3796](https://github.com/xavidop/genkit-aws-bedrock-go/commit/0fa37961f5cf9de2f267845b7da1bcb1680f07cd))

## [1.1.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.1.0...v1.1.1) (2025-08-11)

### 🐛 Bug Fixes

* bump version ([5082823](https://github.com/xavidop/genkit-aws-bedrock-go/commit/5082823a43e7b1ab338bc98fdfa07c65ff9212a8))

## [1.1.0](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.0.4...v1.1.0) (2025-08-05)

### 🚀 Features

* addded the way to DefineModels ([2ccdf70](https://github.com/xavidop/genkit-aws-bedrock-go/commit/2ccdf708725ddbaf3ebfa64813b3b8d3a887309f))

## [1.0.4](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.0.3...v1.0.4) (2025-08-01)

### 🐛 Bug Fixes

* license ([b2716ac](https://github.com/xavidop/genkit-aws-bedrock-go/commit/b2716acfe9cb845884819b0204dacf24368d387c))

## [1.0.3](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.0.2...v1.0.3) (2025-07-31)

### 🐛 Bug Fixes

* cicd ([76bbd52](https://github.com/xavidop/genkit-aws-bedrock-go/commit/76bbd52fdb24e6373db78c50f189a69d7d01ddbe))

## [1.0.2](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.0.1...v1.0.2) (2025-07-31)

### 🐛 Bug Fixes

* sponsors ([211076a](https://github.com/xavidop/genkit-aws-bedrock-go/commit/211076aac17031c280475a9ecd88bec4059a55b8))

## [1.0.1](https://github.com/xavidop/genkit-aws-bedrock-go/compare/v1.0.0...v1.0.1) (2025-07-31)

### 🐛 Bug Fixes

* cicd ([#3](https://github.com/xavidop/genkit-aws-bedrock-go/issues/3)) ([ec83449](https://github.com/xavidop/genkit-aws-bedrock-go/commit/ec834495cfe5053501961168326732d5485f346c))

## 1.0.0 (2025-07-31)

### 🐛 Bug Fixes

* added lock ([46f59d2](https://github.com/xavidop/genkit-aws-bedrock-go/commit/46f59d2a815338228787bcce76b3c240f2ae6ee6))
* cicd ([9e8885d](https://github.com/xavidop/genkit-aws-bedrock-go/commit/9e8885dd7c0c9f0a6d4d8f80659b28b021765f5c))
* CICD ([2486d6f](https://github.com/xavidop/genkit-aws-bedrock-go/commit/2486d6f77109fc77e9b3f93e6514f660065c3be8))

### ⚙️ Continuous Integration

* **deps:** bump codecov/codecov-action from 4 to 5 ([#1](https://github.com/xavidop/genkit-aws-bedrock-go/issues/1)) ([8dc11d4](https://github.com/xavidop/genkit-aws-bedrock-go/commit/8dc11d49ad2ce18265894f816953d17b5a533f6f))
* **deps:** bump golangci/golangci-lint-action from 6 to 8 ([#2](https://github.com/xavidop/genkit-aws-bedrock-go/issues/2)) ([0a54ed2](https://github.com/xavidop/genkit-aws-bedrock-go/commit/0a54ed2c4dc7c2b774da68f94a7fcc88d2d89008))

## [Unreleased]

### Added
- Initial AWS Bedrock Plugin for Genkit Go
- Support for text generation models (Anthropic Claude, Amazon Nova, Meta Llama, Mistral)
- Support for image generation models (Amazon Titan Image Generator)
- Support for embedding models (Amazon Titan, Cohere)
- Streaming support for real-time responses
- Tool calling capabilities with schema validation
- Multimodal support for text + image inputs
- Comprehensive examples demonstrating all features

### Changed
- N/A

### Deprecated
- N/A

### Removed
- N/A

### Fixed
- N/A

### Security
- N/A

---

## Template for Future Releases

```markdown
## [X.Y.Z] - YYYY-MM-DD

### Added
- New features

### Changed
- Changes in existing functionality

### Deprecated
- Soon-to-be removed features

### Removed
- Removed features

### Fixed
- Bug fixes

### Security
- Security improvements
```

---

**Note**: This changelog is automatically updated by GoReleaser for tagged releases. The above template shows the general structure for manual updates if needed.
