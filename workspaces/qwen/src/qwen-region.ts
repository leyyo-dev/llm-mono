// samet-define:literal
const ITEMS = ['international', 'china'] as const;
/** Where the API of Alibaba Cloud Model Studio runs: Singapore, or mainland China. */
export type QwenRegion = (typeof ITEMS)[number];
/** The regions of Alibaba Cloud Model Studio. */
export const QwenRegionItems: readonly [QwenRegion, ...QwenRegion[]] = ITEMS;
