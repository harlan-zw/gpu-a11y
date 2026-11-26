import antfu from '@antfu/eslint-config'
import harlanzw from 'eslint-plugin-harlanzw'

export default antfu(
  {
    type: 'lib',
    rules: {
      'no-use-before-define': 'off',
      'node/prefer-global/process': 'off',
      'node/prefer-global/buffer': 'off',
    },
  },
  {
    ignores: ['training/**', 'weights/**', 'eval/.cache/**', 'eval/history.json'],
  },
  {
    files: ['**/test/**/*.ts', '**/test/**/*.js', 'eval/**/*.ts'],
    rules: {
      'ts/no-unsafe-function-type': 'off',
      'no-console': 'off',
    },
  },
  ...harlanzw({ link: true, nuxt: false, vue: false }),
)
