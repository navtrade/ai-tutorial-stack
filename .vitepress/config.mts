import { defineConfig } from 'vitepress'

// GitHub Pages 项目站点的访问路径是 /<仓库名>/，本地开发仍用根路径。
// CI 构建时会根据仓库名注入 VITEPRESS_BASE，无需手动改这里。
const base = process.env.VITEPRESS_BASE || '/'

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base,
  title: "My Awesome Project",
  description: "A VitePress Site",
  themeConfig: {
    // https://vitepress.dev/reference/default-theme-config
    nav: [
      { text: '首页', link: '/' },
      { text: 'NLP 教程', link: '/nlp/01-introduction' },
      { text: '深度学习教程', link: '/deep-learning/01-overview' }
    ],

    sidebar: {
      '/nlp/': [
        {
          text: 'NLP 教程',
          items: [
            { text: '导论与环境准备', link: '/nlp/01-introduction' }
          ]
        }
      ],
      '/deep-learning/': [
        {
          text: '深度学习教程',
          items: [
            { text: '概述与神经网络基础', link: '/deep-learning/01-overview' }
          ]
        }
      ],
      '/': [
        {
          text: '示例',
          items: [
            { text: 'Markdown Examples', link: '/markdown-examples' },
            { text: 'Runtime API Examples', link: '/api-examples' }
          ]
        }
      ]
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/vuejs/vitepress' }
    ]
  }
})
