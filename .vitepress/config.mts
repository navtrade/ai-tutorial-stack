import { defineConfig } from 'vitepress'

// GitHub Pages 项目站点的访问路径是 /<仓库名>/，本地开发仍用根路径。
// CI 构建时会根据仓库名注入 VITEPRESS_BASE，无需手动改这里。
const base = process.env.VITEPRESS_BASE || '/'

// https://vitepress.dev/reference/site-config
export default defineConfig({
  base,
  title: "AI 教程栈",
  description: "大模型系列课程笔记",
  // 启用 LaTeX 公式渲染（数学基础、机器学习教程含大量公式）
  markdown: {
    math: true
  },
  themeConfig: {
    // https://vitepress.dev/reference/default-theme-config
    nav: [
      { text: '首页', link: '/' },
      { text: '数学基础', link: '/math/01-calculus' },
      { text: '数据分析', link: '/data-analysis/01-overview' },
      { text: '机器学习', link: '/ml/01-overview' },
      { text: '深度学习', link: '/deep-learning/01-overview' },
      { text: 'NLP', link: '/nlp/01-introduction' },
    ],

    sidebar: {
      '/math/': [
        {
          text: '数学基础',
          items: [
            { text: '高等数学', link: '/math/01-calculus' },
            { text: '线性代数', link: '/math/02-linear-algebra' },
            { text: '概率论', link: '/math/03-probability' }
          ]
        }
      ],
      '/ml/': [
        {
          text: '机器学习',
          items: [
            { text: '机器学习概述', link: '/ml/01-overview' },
            { text: '机器学习基本理论', link: '/ml/02-fundamentals' },
            { text: 'KNN 算法', link: '/ml/03-knn' },
            { text: '线性回归', link: '/ml/04-linear-regression' },
            { text: '逻辑回归', link: '/ml/05-logistic-regression' },
            { text: '感知机', link: '/ml/06-perceptron' },
            { text: '其他监督学习算法', link: '/ml/07-other-supervised' },
            { text: '无监督学习', link: '/ml/08-unsupervised' }
          ]
        }
      ],
      '/data-analysis/': [
        {
          text: '数据分析教程',
          items: [
            { text: '数据分析概述与环境搭建', link: '/data-analysis/01-overview' },
            { text: 'Numpy 科学计算', link: '/data-analysis/02-numpy' },
            { text: 'Pandas 数据分析', link: '/data-analysis/03-pandas' },
            { text: '数据可视化', link: '/data-analysis/04-visualization' },
            { text: '项目实战：房地产市场洞察', link: '/data-analysis/05-project' }
          ]
        }
      ],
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
