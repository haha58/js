// server/src/scripts/ingest.js
// 文档入库脚本，执行一次即可，知识库更新时重新执行
// 运行：node src/scripts/ingest.js

import { readFileSync }        from 'fs';
import { join, dirname }       from 'path';
import { fileURLToPath }       from 'url';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { PGVectorStore }       from '@langchain/community/vectorstores/pgvector';
import { Document }            from '@langchain/core/documents';
import { embeddings }          from '../models/embedding.js';
import { pool, createPool, pgConfig } from '../db/postgres.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

const PG_CONFIG = {
  pool,
  tableName: 'knowledge_embeddings',
  dimensions: 1024, //如果是质谱 AI，维度为 1536，阿里云百炼为 1024
  columns: {
    idColumnName:       'id',
    vectorColumnName:   'embedding',
    contentColumnName:  'content',
    metadataColumnName: 'metadata',
  },
};

const quoteIdentifier = (value) => `"${String(value).replaceAll('"', '""')}"`;

const ensureDatabase = async () => {
  const targetDatabase = pgConfig.database;
  const maintenanceDatabase = process.env.PG_MAINTENANCE_DATABASE || 'postgres';

  if (targetDatabase === maintenanceDatabase) {
    return;
  }

  const maintenancePool = createPool({ database: maintenanceDatabase });
  const client = await maintenancePool.connect();

  try {
    const result = await client.query(
      'SELECT 1 FROM pg_database WHERE datname = $1',
      [targetDatabase]
    );

    if (result.rowCount === 0) {
      console.log(`数据库 "${targetDatabase}" 不存在，正在创建...`);
      await client.query(`CREATE DATABASE ${quoteIdentifier(targetDatabase)}`);
    }
  } finally {
    client.release();
    await maintenancePool.end();
  }
};

const loadDocs = () => {
  const files = ['products.md', 'policies.md'];
  return files.map((file) => {
    const content = readFileSync(
      join(__dirname, '../data/knowledge', file),
      'utf-8'
    );
    return new Document({ pageContent: content, metadata: { source: file } });
  });
};

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize:    500,
  chunkOverlap: 50,
});

const ingest = async () => {
  console.log('开始处理文档...');

  await ensureDatabase();

  const docs   = loadDocs();
  const chunks = await splitter.splitDocuments(docs);
  console.log(`切分完成，共 ${chunks.length} 个片段`);

  // 清空旧数据（全量更新场景）
  const client = await pool.connect();
  try {
    await client.query('DROP TABLE IF EXISTS knowledge_embeddings;');
  } finally {
    client.release();
  }

  await PGVectorStore.fromDocuments(chunks, embeddings, PG_CONFIG);

  console.log('入库完成');
};

ingest()
  .catch((err) => {
    console.error('入库失败：', err.message);
    process.exitCode = 1;
  })
  .finally(async () => {
    await pool.end().catch(() => {});
  });