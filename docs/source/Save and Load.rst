
Save and Load
''''''''''''''

Saving and loading models is desired as the learning proces of a model for ``pixmotion`` can take up to hours.
In order to accomplish this, we created two functions: function :func:`pixmotion.save` and function :func:`pixmotion.load`
Below we illustrate how to save and load models.


Saving
----------------

Saving a learned model can be done using the function :func:`pixmotion.save`:

.. code:: python

    import pixmotion

    # Load example data
    X,y_true = pixmotion.load_example()

    # Learn model
    model = pixmotion.fit_transform(X, y_true, pos_label='bad')

    Save model
    status = pixmotion.save(model, 'learned_model_v1')



Loading
----------------------

Loading a learned model can be done using the function :func:`pixmotion.load`:

.. code:: python

    import pixmotion

    # Load model
    model = pixmotion.load(model, 'learned_model_v1')

