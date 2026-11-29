const STATE_COPY: Record<string, { label: string; reflection: string }> = {
  anxious: {
    label: 'Some tension',
    reflection:
      'Your check-in included signals that can sometimes show up during stressful moments. If that feels familiar, a small pause or a conversation with someone you trust may help.',
  },
  angry: {
    label: 'Some frustration',
    reflection:
      'Your check-in included signals that can sometimes accompany frustration. If that feels familiar, you might give yourself a little space and choose one gentle next step.',
  },
  frustrated: {
    label: 'Some frustration',
    reflection:
      'Your check-in included signals that can sometimes accompany frustration. If that feels familiar, you might give yourself a little space and choose one gentle next step.',
  },
  sad: {
    label: 'Lower energy',
    reflection:
      'Your check-in included signals that can sometimes accompany lower mood or energy. A small, kind action or reaching out to someone you trust may help.',
  },
  exhausted: {
    label: 'Some tiredness',
    reflection:
      'Your check-in included signals that can sometimes show up when you are tired or carrying a lot. Rest and support are worthwhile; you do not have to handle everything at once.',
  },
  happy: {
    label: 'Some positive energy',
    reflection:
      'Your check-in included some positive or upbeat signals. Take a moment to notice what has been helping, if that feels useful.',
  },
  neutral: {
    label: 'A steadier moment',
    reflection:
      'Your check-in included mostly steady signals. One check-in is only a snapshot, and you know your own experience best.',
  },
  normal: {
    label: 'A steadier moment',
    reflection:
      'Your check-in included mostly steady signals. One check-in is only a snapshot, and you know your own experience best.',
  },
};

export function getStudentStateLabel(state?: string | null): string {
  return STATE_COPY[(state || '').toLowerCase()]?.label || 'A mix of signals';
}

export function getStudentReflection(state?: string | null): string {
  return (
    STATE_COPY[(state || '').toLowerCase()]?.reflection ||
    'Your check-in included a mix of signals. Take what feels useful and leave what does not; you know your own experience best.'
  );
}
