document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predict-form');
  if (!form) {
    return;
  }

  const defaultValues = {
    temperature: '25',
    rh: '60',
    ws: '15',
    rain: '0',
    ffmc: '85',
    dmc: '10',
    isi: '5',
    class_label: 'No Fire',
    region_label: 'Region A',
  };

  const applyValues = (values) => {
    Object.entries(values).forEach(([name, value]) => {
      const field = form.elements.namedItem(name);
      if (!field) {
        return;
      }

      field.value = value;
    });
  };

  const presetButtons = form.querySelectorAll('[data-preset]');
  presetButtons.forEach((button) => {
    button.addEventListener('click', () => {
      try {
        const values = JSON.parse(button.dataset.preset);
        applyValues(values);
        form.scrollIntoView({ behavior: 'smooth', block: 'start' });
      } catch (error) {
        console.error('Could not apply preset scenario.', error);
      }
    });
  });

  const resetButton = form.querySelector('[data-reset-form]');
  if (resetButton) {
    resetButton.addEventListener('click', () => {
      applyValues(defaultValues);
      form.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }
});
