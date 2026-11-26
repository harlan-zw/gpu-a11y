import { defineBuildConfig } from 'obuild/config'

export default defineBuildConfig({
  entries: [
    {
      type: 'bundle',
      input: [
        './src/index.ts',
        './src/browser.ts',
        './src/webgpu.ts',
        './src/chrome.ts',
        './src/deep.ts',
        './src/cli.ts',
        './src/eslint.ts',
        './src/oxlint.ts',
        './src/axe.ts',
      ],
    },
  ],
})
