import { defineConfig } from 'vitepress'

// GitHub Pages 项目站点的访问路径是 /<仓库名>/，本地开发仍用根路径。
// CI 构建时会根据仓库名注入 VITEPRESS_BASE，无需手动改这里。
const base = process.env.VITEPRESS_BASE || '/'

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base,
  title: "AI 教程栈",
  description: "大模型系列课程笔记",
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
            { text: '导论与环境准备', link: '/nlp/01-introduction' },
            { text: '文本表示', link: '/nlp/03-text-representation' },
            { text: '传统序列模型', link: '/nlp/04-traditional-sequence-models' },
            { text: 'Seq2Seq 模型', link: '/nlp/05-seq2seq' },
            { text: 'Attention 机制', link: '/nlp/06-attention' },
            { text: 'Transformer 模型', link: '/nlp/07-transformer' },
            { text: '预训练模型', link: '/nlp/08-pretrained-models' },
            { text: '附录', link: '/nlp/09-appendix' }
          ]
        }
      ],
      '/deep-learning/': [
        {
          text: '深度学习教程',
          items: [
            { text: '概述与神经网络基础', link: '/deep-learning/01-overview' },
            { text: '神经网络的学习', link: '/deep-learning/03-learning' },
            { text: '反向传播算法', link: '/deep-learning/04-backprop' },
            { text: '学习的技巧', link: '/deep-learning/05-optimization' },
            { text: 'PyTorch 简介', link: '/deep-learning/06-pytorch-intro' },
            { text: '用 PyTorch 进行深度学习', link: '/deep-learning/07-pytorch-practice' },
            { text: '卷积神经网络', link: '/deep-learning/08-cnn' },
            { text: '循环神经网络', link: '/deep-learning/09-rnn' }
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
