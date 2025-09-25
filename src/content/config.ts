import { defineCollection, z } from 'astro:content';

const tutorials = defineCollection({
  type: 'content',
  schema: z.object({
    title: z.string(),
    description: z.string(),
    difficulty: z.string(),
    duration: z.string(),
    tags: z.array(z.string()),
    model: z.string().optional(),
    publishedAt: z.date(),
    author: z.string(),
    featured: z.boolean().optional(),
  }),
});

export const collections = { tutorials };
